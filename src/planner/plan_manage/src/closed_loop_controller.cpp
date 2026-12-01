#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include <Eigen/Eigen>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <scan_planner_msgs/msg/bspline.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/empty.hpp>
#if __has_include(<tf2_geometry_msgs/tf2_geometry_msgs.hpp>)
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#else
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#endif
#if __has_include(<tf2/utils.hpp>)
#include <tf2/utils.hpp>
#else
#include <tf2/utils.h>
#endif

#include "bspline_opt/uniform_bspline.h"

namespace scan_planner
{
class ClosedLoopController : public rclcpp::Node
{
public:
  ClosedLoopController() : Node("closed_loop_controller")
  {
    time_forward_ = declare_parameter<double>("time_forward", 0.8);
    heading_error_threshold_ = declare_parameter<double>("heading_error_threshold", 0.8);
    kp_pos_ = declare_parameter<double>("kp_pos", 0.8);
    kp_yaw_ = declare_parameter<double>("kp_yaw", 1.5);
    max_vx_ = declare_parameter<double>("max_vx", 0.75);
    max_vy_ = declare_parameter<double>("max_vy", 0.35);
    max_vyaw_ = std::min(declare_parameter<double>("max_vyaw", 1.0), kMaxVYawLimit);
    finish_dist_ = declare_parameter<double>("finish_dist", 0.15);
    goal_yaw_tolerance_ = declare_parameter<double>("goal_yaw_tolerance", 0.07);

    bspline_sub_ = create_subscription<scan_planner_msgs::msg::Bspline>(
        "planning/bspline", 10,
        std::bind(&ClosedLoopController::bsplineCallback, this, std::placeholders::_1));
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        "body_pose", rclcpp::SensorDataQoS(),
        std::bind(&ClosedLoopController::odomCallback, this, std::placeholders::_1));
    cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        "cloud", rclcpp::SensorDataQoS(),
        std::bind(&ClosedLoopController::cloudCallback, this, std::placeholders::_1));
    goal_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
        "move_base_simple/goal", 10,
        std::bind(&ClosedLoopController::goalCallback, this, std::placeholders::_1));
    cancel_sub_ = create_subscription<std_msgs::msg::Empty>(
        "/planning/cancel", 10,
        std::bind(&ClosedLoopController::cancelCallback, this, std::placeholders::_1));
    cmd_vel_pub_ = create_publisher<geometry_msgs::msg::Twist>("cmd_vel", 20);
    execution_frozen_pub_ = create_publisher<std_msgs::msg::Bool>("planning/go2_execution_frozen", 10);
    contact_stall_pub_ = create_publisher<std_msgs::msg::Empty>("/planning/contact_stall", 10);
    cmd_timer_ = create_wall_timer(std::chrono::milliseconds(10),
                                   std::bind(&ClosedLoopController::cmdCallback, this));
    last_update_time_ = now();
    cancel_hold_until_ = last_update_time_;
    retreat_until_ = last_update_time_;
    align_start_time_ = last_update_time_;
    last_cloud_time_ = rclcpp::Time(0, 0, get_clock()->get_clock_type());
    RCLCPP_INFO(get_logger(), "Closed-loop controller ready");
  }

private:
  static constexpr double kMaxVYawLimit = 1.0;

  static double normalizeAngle(double angle)
  {
    while (angle > M_PI) angle -= 2.0 * M_PI;
    while (angle < -M_PI) angle += 2.0 * M_PI;
    return angle;
  }

  static Eigen::Vector2d clampNorm(const Eigen::Vector2d &value, double max_norm)
  {
    const double norm = value.norm();
    return (norm <= max_norm || norm < 1e-6) ? value : value / norm * max_norm;
  }

  double estimateDesiredYaw(double t_cur, const Eigen::Vector3d &pos_des) const
  {
    const double t_look = std::min(traj_duration_, t_cur + time_forward_);
    Eigen::Vector3d direction = traj_[0].evaluateDeBoorT(t_look) - pos_des;
    if (direction.head<2>().squaredNorm() < 1e-4)
      direction = traj_[1].evaluateDeBoorT(t_cur);
    return direction.head<2>().squaredNorm() < 1e-4
        ? odom_yaw_ : std::atan2(direction.y(), direction.x());
  }

  void publishStop(double yaw_rate = 0.0)
  {
    geometry_msgs::msg::Twist cmd;
    cmd.angular.z = std::clamp(yaw_rate, -max_vyaw_, max_vyaw_);
    cmd_vel_pub_->publish(cmd);
  }

  void publishExecutionFrozen(bool frozen)
  {
    std_msgs::msg::Bool msg;
    msg.data = frozen;
    execution_frozen_pub_->publish(msg);
  }

  void bsplineCallback(const scan_planner_msgs::msg::Bspline::ConstSharedPtr msg)
  {
    if (msg->traj_id < 0 || now() < cancel_hold_until_)
    {
      // NOTE: traj_id < 0 is a temporary planner EMERGENCY_STOP pause, NOT a user cancel;
      // preserve has_goal_yaw_ so final heading alignment still runs after replan & arrival!
      receive_traj_ = false;
      aligning_final_yaw_ = false;
      traj_done_wait_ = 0.0;
      publishExecutionFrozen(false);
      publishStop();
      RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                           "Received stop/superseded B-spline (traj_id=%lld) -> keeping stopped",
                           static_cast<long long>(msg->traj_id));
      return;
    }
    if (msg->pos_pts.empty() || msg->knots.empty() || msg->order <= 0)
    {
      RCLCPP_WARN(get_logger(), "Ignoring invalid B-spline");
      return;
    }
    Eigen::MatrixXd points(3, msg->pos_pts.size());
    for (size_t i = 0; i < msg->pos_pts.size(); ++i)
      points.col(i) << msg->pos_pts[i].x, msg->pos_pts[i].y, msg->pos_pts[i].z;
    Eigen::VectorXd knots(msg->knots.size());
    for (size_t i = 0; i < msg->knots.size(); ++i) knots(i) = msg->knots[i];
    UniformBspline position(points, msg->order, 0.1);
    position.setKnot(knots);
    traj_ = {position, position.getDerivative()};
    traj_.push_back(traj_[1].getDerivative());
    traj_duration_ = traj_[0].getTimeSum();
    traj_id_ = msg->traj_id;
    exec_time_ = 0.0;
    traj_done_wait_ = 0.0;
    last_update_time_ = now();
    aligning_final_yaw_ = false;
    receive_traj_ = true;
    RCLCPP_INFO(get_logger(), "Received trajectory %lld, duration %.3fs",
                static_cast<long long>(traj_id_), traj_duration_);
  }

  void goalCallback(const geometry_msgs::msg::PoseStamped::ConstSharedPtr msg)
  {
    goal_pos_ << msg->pose.position.x, msg->pose.position.y;
    traj_done_wait_ = 0.0;
    const auto &q = msg->pose.orientation;
    const double q_norm2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    if (q_norm2 > 0.25)
    {
      goal_yaw_ = tf2::getYaw(q);
      has_goal_yaw_ = true;
      RCLCPP_INFO(get_logger(), "Goal received: (%.2f, %.2f) heading=%.1f deg",
                  goal_pos_.x(), goal_pos_.y(), goal_yaw_ * 180.0 / M_PI);
      if (have_odom_ && (goal_pos_ - odom_pos_.head<2>()).norm() <= 0.40)
      {
        receive_traj_ = false;
        aligning_final_yaw_ = true;
        align_start_time_ = now();
        turn_dir_lock_ = 0;
        RCLCPP_INFO(get_logger(), "In-place heading goal -> aligning yaw to %.1f deg",
                    goal_yaw_ * 180.0 / M_PI);
      }
      else
      {
        aligning_final_yaw_ = false;
      }
    }
    else
    {
      has_goal_yaw_ = false;
      aligning_final_yaw_ = false;
      RCLCPP_INFO(get_logger(), "Goal received: (%.2f, %.2f) heading=auto",
                  goal_pos_.x(), goal_pos_.y());
    }
  }

  void odomCallback(const nav_msgs::msg::Odometry::ConstSharedPtr msg)
  {
    odom_pos_ << msg->pose.pose.position.x, msg->pose.pose.position.y, msg->pose.pose.position.z;
    odom_yaw_ = tf2::getYaw(msg->pose.pose.orientation);
    have_odom_ = true;
  }

  void cloudCallback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr msg)
  {
    double min_r = 10.0;
    double front_min_x = 10.0;
    double left_flank_min = 10.0;
    double right_flank_min = 10.0;
    Eigen::Vector2d closest(0.0, 0.0);
    bool rear_clear = true;
    try
    {
      sensor_msgs::PointCloud2ConstIterator<float> ix(*msg, "x");
      sensor_msgs::PointCloud2ConstIterator<float> iy(*msg, "y");
      sensor_msgs::PointCloud2ConstIterator<float> iz(*msg, "z");
      for (; ix != ix.end(); ++ix, ++iy, ++iz)
      {
        const double x = static_cast<double>(*ix);
        const double y = static_cast<double>(*iy);
        const double z = static_cast<double>(*iz);
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
          continue;
        // Body-frame height filter: floor sits near z=-0.38m; stool legs & chair seats sit in [-0.28, +0.48]m
        if (z < -0.28 || z > 0.48)
          continue;
        const double r = std::hypot(x, y);
        if (r < 0.18 || r > 0.85)
          continue;
        if (r < min_r)
        {
          min_r = r;
          closest << x, y;
        }
        // Independent frontal corridor guard so closer side legs never mask a frontal chair/table hit
        if (x >= 0.16 && x <= 0.75 && std::abs(y) <= 0.28 && x < front_min_x)
          front_min_x = x;
        // Lateral flank guards for right/left table legs that hook swinging Go2 legs during turns
        if (x >= -0.32 && x <= 0.38)
        {
          if (y >= 0.22 && y <= 0.48 && y < left_flank_min)
            left_flank_min = y;
          if (y <= -0.22 && y >= -0.48 && std::abs(y) < right_flank_min)
            right_flank_min = std::abs(y);
        }
        if (x < -0.20 && x > -0.58 && std::abs(y) <= 0.24)
          rear_clear = false;
      }
    }
    catch (const std::exception &)
    {
      return;
    }
    min_sweep_dist_ = min_r;
    front_min_x_ = front_min_x;
    left_flank_min_ = left_flank_min;
    right_flank_min_ = right_flank_min;
    closest_obs_body_ = closest;
    rear_clear_ = rear_clear;
    last_cloud_time_ = now();
  }

  void cancelCallback(const std_msgs::msg::Empty::ConstSharedPtr)
  {
    receive_traj_ = false;
    aligning_final_yaw_ = false;
    has_goal_yaw_ = false;
    turn_dir_lock_ = 0;
    stall_active_time_ = 0.0;
    stall_anchor_valid_ = false;
    retreat_until_ = now();
    cancel_hold_until_ = now() + rclcpp::Duration::from_seconds(0.25);
    publishExecutionFrozen(false);
    publishStop();
    RCLCPP_WARN(get_logger(), "Received /planning/cancel -> trajectory cleared and velocity stopped");
  }

  void cmdCallback()
  {
    const auto current_time = now();

    // Protective short retreat after detecting physical collision/wedge against an unseen overhang
    if (have_odom_ && current_time < retreat_until_)
    {
      publishExecutionFrozen(true);
      geometry_msgs::msg::Twist back_cmd;
      back_cmd.linear.x = rear_clear_ ? -0.18 : 0.0;
      cmd_vel_pub_->publish(back_cmd);
      last_update_time_ = current_time;
      return;
    }

    // Final goal heading alignment (either after arriving at goal XY or for in-place turn goals)
    if (have_odom_ && aligning_final_yaw_)
    {
      const double align_err = normalizeAngle(goal_yaw_ - odom_yaw_);
      const double elapsed = (current_time - align_start_time_).seconds();
      if (std::abs(align_err) <= goal_yaw_tolerance_ || elapsed > 9.0)
      {
        aligning_final_yaw_ = false;
        has_goal_yaw_ = false;
        turn_dir_lock_ = 0;
        publishExecutionFrozen(false);
        publishStop();
        RCLCPP_INFO(get_logger(), "Goal heading aligned (err=%.1f deg, t=%.2fs)",
                    align_err * 180.0 / M_PI, elapsed);
        last_update_time_ = current_time;
        return;
      }

      if (std::abs(align_err) > 1.8)
      {
        if (turn_dir_lock_ == 0)
          turn_dir_lock_ = (align_err >= 0.0) ? 1 : -1;
      }
      else if (std::abs(align_err) < 0.75)
      {
        turn_dir_lock_ = 0;
      }
      double eff_err = align_err;
      if (turn_dir_lock_ != 0 && std::abs(align_err) > 1.2)
        eff_err = turn_dir_lock_ * std::abs(align_err);

      const bool cloud_valid = (last_cloud_time_.nanoseconds() > 0) &&
                               ((current_time - last_cloud_time_).seconds() < 0.6);
      const double max_turn = (cloud_valid && min_sweep_dist_ < 0.34) ? 0.38 : max_vyaw_;
      double wz = std::clamp(kp_yaw_ * eff_err, -max_turn, max_turn);
      if (std::abs(wz) < 0.22)
        wz = (eff_err >= 0.0) ? 0.22 : -0.22;
      publishExecutionFrozen(true);
      publishStop(wz);
      last_update_time_ = current_time;
      return;
    }

    if (!receive_traj_ || !have_odom_)
    {
      turn_dir_lock_ = 0;
      stall_active_time_ = 0.0;
      stall_anchor_valid_ = false;
      publishExecutionFrozen(false);
      publishStop();
      return;
    }
    double dt = (current_time - last_update_time_).seconds();
    if (dt < 0.0 || dt > 0.2) dt = 0.0;

    const double t_eval = std::min(exec_time_, traj_duration_);
    Eigen::Vector3d pos_des = traj_[0].evaluateDeBoorT(t_eval);
    const double yaw_error = normalizeAngle(estimateDesiredYaw(t_eval, pos_des) - odom_yaw_);

    // Prevent +-180 deg spin oscillation by latching rotation sign during large reversals
    if (std::abs(yaw_error) > 1.8)
    {
      if (turn_dir_lock_ == 0)
        turn_dir_lock_ = (yaw_error >= 0.0) ? 1 : -1;
    }
    else if (std::abs(yaw_error) < 0.75)
    {
      turn_dir_lock_ = 0;
    }
    double effective_yaw_err = yaw_error;
    if (turn_dir_lock_ != 0 && std::abs(yaw_error) > 1.2)
      effective_yaw_err = turn_dir_lock_ * std::abs(yaw_error);

    const double yaw_command = std::clamp(kp_yaw_ * effective_yaw_err, -max_vyaw_, max_vyaw_);

    const bool have_cloud_ever = (last_cloud_time_.nanoseconds() > 0);
    const double cloud_age = have_cloud_ever ? (current_time - last_cloud_time_).seconds() : 0.0;
    const bool cloud_valid = have_cloud_ever && (cloud_age < 0.6);

    // Fail-safe blind stop: if LiDAR stream drops/stalls while executing, NEVER turn off
    // obstacle guards and drive forward blindly!
    if (have_cloud_ever && !cloud_valid)
    {
      publishExecutionFrozen(true);
      publishStop();
      RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 1000,
          "LiDAR cloud stale (%.2fs > 0.60s) -> fail-safe STOP (refusing to drive blind)",
          cloud_age);
      last_update_time_ = current_time;
      return;
    }

    const bool tight_space = cloud_valid && (min_sweep_dist_ < 0.48);
    // Smart quadruped retreat: when escaping backward inside a cluttered stool pocket,
    // back out smoothly along the planned escape trajectory BEFORE spinning 180 deg in place
    const bool reverse_escape = (std::abs(yaw_error) > 1.35) && tight_space && rear_clear_;

    if (std::abs(yaw_error) > heading_error_threshold_ && !reverse_escape)
    {
      publishExecutionFrozen(true);
      double safe_yaw = yaw_command;
      if (cloud_valid && min_sweep_dist_ < 0.34)
        safe_yaw = std::clamp(safe_yaw, -0.35, 0.35);
      publishStop(safe_yaw);
      last_update_time_ = current_time;
      return;
    }

    publishExecutionFrozen(false);
    exec_time_ = std::min(traj_duration_, exec_time_ + dt);
    last_update_time_ = current_time;
    pos_des = traj_[0].evaluateDeBoorT(exec_time_);
    const Eigen::Vector3d vel_des = traj_[1].evaluateDeBoorT(exec_time_);
    const Eigen::Vector2d pos_error(pos_des.x() - odom_pos_.x(), pos_des.y() - odom_pos_.y());
    const Eigen::Vector2d vel_world = clampNorm(
        Eigen::Vector2d(vel_des.x(), vel_des.y()) + kp_pos_ * pos_error,
        std::max(max_vx_, max_vy_));
    const double c = std::cos(odom_yaw_);
    const double s = std::sin(odom_yaw_);
    double cmd_vx = std::clamp(c * vel_world.x() + s * vel_world.y(), -max_vx_, max_vx_);
    double cmd_vy = std::clamp(-s * vel_world.x() + c * vel_world.y(), -max_vy_, max_vy_);
    double cmd_wz = yaw_command;

    if (reverse_escape)
    {
      cmd_vx = std::clamp(cmd_vx, -0.22, 0.15);
      cmd_vy = std::clamp(cmd_vy, -0.14, 0.14);
      cmd_wz = std::clamp(cmd_wz, -0.30, 0.30);
    }

    // Reactive leg-guard: prevent stepping/swinging into dangerously close stool legs (<0.34m)
    if (cloud_valid && min_sweep_dist_ < 0.34 && closest_obs_body_.norm() > 1e-3)
    {
      const Eigen::Vector2d obs_dir = closest_obs_body_.normalized();
      Eigen::Vector2d cmd_xy(cmd_vx, cmd_vy);
      const double inward = cmd_xy.dot(obs_dir);
      if (inward > 0.0)
        cmd_xy -= inward * obs_dir;
      const double push = std::clamp((0.34 - min_sweep_dist_) * 0.9, 0.0, 0.14);
      cmd_xy -= push * obs_dir;
      cmd_vx = std::clamp(cmd_xy.x(), -0.22, max_vx_);
      cmd_vy = std::clamp(cmd_xy.y(), -max_vy_, max_vy_);
      cmd_wz = std::clamp(cmd_wz, -0.35, 0.35);
    }

    // Independent frontal corridor guard: never allow full forward speed into a frontal obstacle
    // even when a side leg happens to be slightly closer than the front obstacle.
    if (cloud_valid && front_min_x_ < 0.50)
    {
      if (front_min_x_ <= 0.36)
      {
        if (cmd_vx > 0.0)
          cmd_vx = 0.0;
        if (front_min_x_ < 0.32 && rear_clear_)
          cmd_vx = std::min(cmd_vx, -0.14);
      }
      else
      {
        const double scale = (front_min_x_ - 0.36) / (0.50 - 0.36);
        cmd_vx = std::min(cmd_vx, max_vx_ * scale);
      }
    }

    // Turn-safe lateral flank guard: slow down and soften turn rate when turning into a close
    // table/chair leg on the inside flank so swinging Go2 legs do not hook onto furniture legs.
    if (cloud_valid)
    {
      if (cmd_wz < -0.05 && right_flank_min_ < 0.38)
      {
        cmd_vx = std::min(cmd_vx, 0.18);
        cmd_wz = std::max(cmd_wz, -0.38);
        if (right_flank_min_ < 0.30)
          cmd_vy = std::max(cmd_vy, 0.10);
      }
      else if (cmd_wz > 0.05 && left_flank_min_ < 0.38)
      {
        cmd_vx = std::min(cmd_vx, 0.18);
        cmd_wz = std::min(cmd_wz, 0.38);
        if (left_flank_min_ < 0.30)
          cmd_vy = std::min(cmd_vy, -0.10);
      }
    }

    // Physical contact / leg-snag stall guard: track across ALL active trajectory execution
    // (including when frontal guard clamps cmd_vx=0 or while turning with a hooked leg!) so
    // oscillating against a table leg never resets the stall timer.
    const Eigen::Vector2d cur_xy(odom_pos_.x(), odom_pos_.y());
    const bool actively_trying_to_move =
        !reverse_escape &&
        (pos_error.norm() > finish_dist_ + 0.10 || (exec_time_ < traj_duration_ - 0.15));
    if (actively_trying_to_move)
    {
      if (!stall_anchor_valid_)
      {
        stall_anchor_xy_ = cur_xy;
        stall_anchor_valid_ = true;
        stall_active_time_ = 0.0;
      }
      else
      {
        const double moved = (cur_xy - stall_anchor_xy_).norm();
        if (moved >= 0.14)
        {
          stall_anchor_xy_ = cur_xy;
          stall_active_time_ = 0.0;
        }
        else
        {
          stall_active_time_ += dt;
          const double stall_limit = (cmd_vx >= 0.20) ? 1.5 : 2.1;
          if (stall_active_time_ >= stall_limit)
          {
            RCLCPP_WARN(
                get_logger(),
                "Physical contact/leg-snag stall detected (cmd_vx=%.2f, moved=%.2fm in %.1fs) -> backing up & marking obstacle",
                cmd_vx, moved, stall_active_time_);
            contact_stall_pub_->publish(std_msgs::msg::Empty());
            stall_active_time_ = 0.0;
            stall_anchor_valid_ = false;
            receive_traj_ = false;
            retreat_until_ = current_time + rclcpp::Duration::from_seconds(0.85);
            publishExecutionFrozen(true);
            geometry_msgs::msg::Twist back_cmd;
            back_cmd.linear.x = rear_clear_ ? -0.18 : 0.0;
            cmd_vel_pub_->publish(back_cmd);
            return;
          }
        }
      }
    }
    else
    {
      stall_active_time_ = 0.0;
      stall_anchor_valid_ = false;
    }

    if (exec_time_ >= traj_duration_)
      traj_done_wait_ += dt;
    else
      traj_done_wait_ = 0.0;

    geometry_msgs::msg::Twist command;
    command.linear.x = cmd_vx;
    command.linear.y = cmd_vy;
    command.angular.z = cmd_wz;
    const double goal_dist_xy = (goal_pos_ - odom_pos_.head<2>()).norm();
    const bool settled_near_goal = (traj_done_wait_ >= 1.2) && (goal_dist_xy <= 0.45);
    if (exec_time_ >= traj_duration_ && (pos_error.norm() < finish_dist_ || settled_near_goal))
    {
      command = geometry_msgs::msg::Twist();
      receive_traj_ = false;
      turn_dir_lock_ = 0;
      traj_done_wait_ = 0.0;
      if (has_goal_yaw_ && goal_dist_xy <= 0.65)
      {
        const double final_err = normalizeAngle(goal_yaw_ - odom_yaw_);
        if (std::abs(final_err) > goal_yaw_tolerance_)
        {
          aligning_final_yaw_ = true;
          align_start_time_ = current_time;
          RCLCPP_INFO(get_logger(), "Reached goal XY (d=%.2fm) -> rotating in place to %.1f deg (err=%.1f deg)",
                      goal_dist_xy, goal_yaw_ * 180.0 / M_PI, final_err * 180.0 / M_PI);
        }
        else
        {
          has_goal_yaw_ = false;
        }
      }
    }
    cmd_vel_pub_->publish(command);
  }

  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr execution_frozen_pub_;
  rclcpp::Publisher<std_msgs::msg::Empty>::SharedPtr contact_stall_pub_;
  rclcpp::Subscription<scan_planner_msgs::msg::Bspline>::SharedPtr bspline_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr goal_sub_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr cancel_sub_;
  rclcpp::TimerBase::SharedPtr cmd_timer_;
  bool receive_traj_{false};
  bool have_odom_{false};
  bool has_goal_yaw_{false};
  bool aligning_final_yaw_{false};
  Eigen::Vector2d goal_pos_{Eigen::Vector2d::Zero()};
  double goal_yaw_{0.0};
  int turn_dir_lock_{0};
  double min_sweep_dist_{10.0};
  double front_min_x_{10.0};
  double left_flank_min_{10.0};
  double right_flank_min_{10.0};
  Eigen::Vector2d closest_obs_body_{Eigen::Vector2d::Zero()};
  bool rear_clear_{true};
  Eigen::Vector2d stall_anchor_xy_{Eigen::Vector2d::Zero()};
  bool stall_anchor_valid_{false};
  double stall_active_time_{0.0};
  std::vector<UniformBspline> traj_;
  double traj_duration_{0.0};
  std::int64_t traj_id_{0};
  Eigen::Vector3d odom_pos_{Eigen::Vector3d::Zero()};
  double odom_yaw_{0.0};
  double exec_time_{0.0};
  double traj_done_wait_{0.0};
  rclcpp::Time last_update_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time cancel_hold_until_{0, 0, RCL_ROS_TIME};
  rclcpp::Time retreat_until_{0, 0, RCL_ROS_TIME};
  rclcpp::Time align_start_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_cloud_time_{0, 0, RCL_ROS_TIME};
  double time_forward_, heading_error_threshold_, kp_pos_, kp_yaw_;
  double max_vx_, max_vy_, max_vyaw_, finish_dist_, goal_yaw_tolerance_;
};
}  // namespace scan_planner

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<scan_planner::ClosedLoopController>());
  rclcpp::shutdown();
  return 0;
}
