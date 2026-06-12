#include <moveit/task_constructor/task.h>

#include <moveit/task_constructor/stages/fixed_state.h>
#include <moveit/task_constructor/solvers/cartesian_path.h>
#include <moveit/task_constructor/solvers/pipeline_planner.h>
#include <moveit/task_constructor/solvers/joint_interpolation.h>
#include <moveit/task_constructor/stages/current_state.h>
#include <moveit/task_constructor/stages/move_to.h>
#include <moveit/task_constructor/stages/move_relative.h>
#include <moveit/task_constructor/stages/connect.h>

#include <rclcpp/rclcpp.hpp>
#include <moveit/planning_scene/planning_scene.hpp>

using namespace moveit::task_constructor;

std::unique_ptr<SerialContainer> move_through_points(
	const rclcpp::Node::SharedPtr node,
	const std::string& group, const std::string& eef,
	const std::vector<Eigen::Vector3d>& waypoints
) {
	auto c = std::make_unique<SerialContainer>("Move Through Points");
	c->setProperty("group", group);

    auto sampling_planner = std::make_shared<solvers::PipelinePlanner>(node);

    for (size_t i = 0; i < waypoints.size(); ++i) {
        std::string stage_name = "move to point " + std::to_string(i + 1);
        auto stage = std::make_unique<stages::MoveTo>(stage_name, sampling_planner);
        stage->setGroup(group);
		stage->setIKFrame(eef);

		geometry_msgs::msg::PointStamped msg;
		msg.header.frame_id = "world";
		msg.header.stamp = node->now();
		msg.point.x = waypoints[i].x();
		msg.point.y = waypoints[i].y();
		msg.point.z = waypoints[i].z();
		stage->setGoal(msg);
        
        c->insert(std::move(stage));
    }

    return c;
}

std::unique_ptr<SerialContainer> move_through_poses(
	const rclcpp::Node::SharedPtr node,
	const std::string& group, const std::string& eef,
	const std::vector<Eigen::Isometry3d>& poses
) {
	auto c = std::make_unique<SerialContainer>("Move Through Points");
	c->setProperty("group", group);

    auto sampling_planner = std::make_shared<solvers::PipelinePlanner>(node);

    for (size_t i = 0; i < poses.size(); ++i) {
        std::string stage_name = "move to point " + std::to_string(i + 1);
        auto stage = std::make_unique<stages::MoveTo>(stage_name, sampling_planner);
        stage->setGroup(group);
		stage->setIKFrame(eef);

		geometry_msgs::msg::PoseStamped msg;
		msg.header.frame_id = "world";
		msg.header.stamp = node->now();
		Eigen::Vector3d trans(poses[i].translation());
		msg.pose.position.x = trans.x();
		msg.pose.position.y = trans.y();
		msg.pose.position.z = trans.z();
		Eigen::Quaterniond quat(poses[i].rotation());
		msg.pose.orientation.w = quat.w();
		msg.pose.orientation.x = quat.x();
		msg.pose.orientation.y = quat.y();
		msg.pose.orientation.z = quat.z();
		stage->setGoal(msg);
        
        c->insert(std::move(stage));
    }

    return c;
}

Task move_through_6_points(const rclcpp::Node::SharedPtr node) {
	Task t;
	t.stages()->setName("Move Through 6 Points");

	const std::string group = "panda_arm";
	const std::string eef = "panda_hand";

	auto joint_interpolation = std::make_shared<solvers::JointInterpolationPlanner>();

	// start from a fixed robot state
	t.loadRobotModel(node);
	auto scene = std::make_shared<planning_scene::PlanningScene>(t.getRobotModel());
	Eigen::Isometry3d initial_pose;
	{
		auto& state = scene->getCurrentStateNonConst();
		state.setToDefaultValues(state.getJointModelGroup(group), "ready");
		initial_pose = state.getGlobalLinkTransform(eef);

		auto fixed = std::make_unique<stages::FixedState>("initial state");
		fixed->setState(scene);
		t.add(std::move(fixed));
	}

	{
		std::vector<Eigen::Vector3d> waypoints{
			{0.2, 0.0, 0.0},
			{0.2, -0.1, 0.0},
			{0.2, 0.1, -0.05},
			{-0.2, 0.1, 0.0},
			{0.0, 0.1, 0.05},
			{0.0, 0.1, 0.0},
		};

		for (auto& p : waypoints) {
			p += initial_pose.translation();
		}
	
		t.add(move_through_points(node, group, eef, waypoints));
	}

	{  // move from reached state back to the original state, using joint interpolation
		stages::Connect::GroupPlannerVector planners = { { group, joint_interpolation } };
		auto connect = std::make_unique<stages::Connect>("connect", planners);
		t.add(std::move(connect));
	}

	{  // final state is original state again
		auto fixed = std::make_unique<stages::FixedState>("final state");
		fixed->setState(scene);
		t.add(std::move(fixed));
	}

	return t;
}

std::vector<Eigen::Isometry3d> sample_ellipse(
    double a,
    double b,
    int num_samples
) {
	const double t_start = 0.0;
    const double t_end = 2.0 * M_PI;

    std::vector<Eigen::Isometry3d> poses;
    poses.reserve(num_samples);

    for (int i = 0; i <= num_samples; ++i) {
		double k = double(i) / double(num_samples);
        double t = t_start * (1.0 - k) + t_end * k;
        
        // 位置
        double x = a * std::cos(t);
        double y = b * std::sin(t);
        
        // 切线方向 (对参数求导)
        double dx = -a * std::sin(t);
        double dy = b * std::cos(t);
        
        Eigen::Vector3d tangent(dx, dy, 0.0);
        tangent.normalize();
        
        // 法线方向 (椭圆平面法线 = Z轴)
        Eigen::Vector3d normal(0.0, 0.0, 1.0);
        
        // 副法线 = 法线 × 切线，确保右手坐标系
        Eigen::Vector3d binormal = normal.cross(tangent);
        binormal.normalize();
        
        // 重新正交化法线
        normal = tangent.cross(binormal);
        
        // 构建旋转矩阵: 列向量 [tangent, binormal, normal]
        Eigen::Matrix3d R;
        R.col(0) = tangent;
        R.col(1) = binormal;
        R.col(2) = normal;
        
        // 构建 Isometry3d
        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        pose.linear() = R;
        pose.translation() = Eigen::Vector3d(x, y, 0.0);
        
        poses.push_back(pose);
    }
    
    return poses;
}

std::vector<Eigen::Isometry3d> sample_figure_eight(
	double a,
	double b,
    int num_samples
) {
	const double t_start = -M_PI;
    const double t_end = M_PI;

    std::vector<Eigen::Isometry3d> poses;
    poses.reserve(num_samples);

    for (int i = 0; i < num_samples; ++i) {
		double k = double(i) / double(num_samples);
        double t = t_start * (1.0 - k) + t_end * k;
        
        double r = std::sqrt(std::max(std::cos(2.0 * t), 0.0));
        
        // 位置
        double x = a * r * std::cos(t);
        double y = b * r * std::sin(t);
        double z = 0.0;
        
        // 将切向量乘以r来避免除0
        Eigen::Vector3d tangent(-a * std::sin(3.0 * t), b * std::cos(3.0 * t), 0.0);
		tangent.normalize();
        
        // 法线方向 (曲线平面法线 = Z轴)
        Eigen::Vector3d normal(0.0, 0.0, 1.0);
        
        // 副法线
        Eigen::Vector3d binormal = normal.cross(tangent);
        binormal.normalize();
        
        // 构建旋转矩阵
        Eigen::Matrix3d R;
        R.col(0) = tangent;
        R.col(1) = binormal;
        R.col(2) = normal;
        
        // 构建 Isometry3d
        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        pose.linear() = R;
        pose.translation() = Eigen::Vector3d(x, y, z);
        
        poses.push_back(pose);
    }
    
    return poses;
}

Task move_ellipse(const rclcpp::Node::SharedPtr node) {
	Task t;
	t.stages()->setName("Move Ellipse");

	const std::string group = "panda_arm";
	const std::string eef = "panda_hand";

	auto joint_interpolation = std::make_shared<solvers::JointInterpolationPlanner>();

	// start from a fixed robot state
	t.loadRobotModel(node);
	auto scene = std::make_shared<planning_scene::PlanningScene>(t.getRobotModel());
	Eigen::Isometry3d initial_pose;
	{
		auto& state = scene->getCurrentStateNonConst();
		state.setToDefaultValues(state.getJointModelGroup(group), "ready");
		initial_pose = state.getGlobalLinkTransform(eef);

		auto fixed = std::make_unique<stages::FixedState>("initial state");
		fixed->setState(scene);
		t.add(std::move(fixed));
	}

	{
		auto poses = sample_ellipse(0.2, 0.1, 16 + 1);

		for (auto& p : poses) {
			p.linear() = p.rotation() * initial_pose.rotation();
			p.translation() += initial_pose.translation();
		}
	
		t.add(move_through_poses(node, group, eef, poses));
	}

	{  // move from reached state back to the original state, using joint interpolation
		stages::Connect::GroupPlannerVector planners = { { group, joint_interpolation } };
		auto connect = std::make_unique<stages::Connect>("connect", planners);
		t.add(std::move(connect));
	}

	{  // final state is original state again
		auto fixed = std::make_unique<stages::FixedState>("final state");
		fixed->setState(scene);
		t.add(std::move(fixed));
	}

	return t;
}

Task move_figure_eight(const rclcpp::Node::SharedPtr node) {
	Task t;
	t.stages()->setName("Move Figure Eight");

	const std::string group = "panda_arm";
	const std::string eef = "panda_hand";

	auto joint_interpolation = std::make_shared<solvers::JointInterpolationPlanner>();

	// start from a fixed robot state
	t.loadRobotModel(node);
	auto scene = std::make_shared<planning_scene::PlanningScene>(t.getRobotModel());
	Eigen::Isometry3d initial_pose;
	{
		auto& state = scene->getCurrentStateNonConst();
		state.setToDefaultValues(state.getJointModelGroup(group), "ready");
		initial_pose = state.getGlobalLinkTransform(eef);

		auto fixed = std::make_unique<stages::FixedState>("initial state");
		fixed->setState(scene);
		t.add(std::move(fixed));
	}

	{
		auto poses = sample_figure_eight(0.2, 0.2, 16 + 1);

		for (auto& p : poses) {
			p.linear() = p.rotation() * initial_pose.rotation();
			p.translation() += initial_pose.translation();
		}
	
		t.add(move_through_poses(node, group, eef, poses));
	}

	{  // move from reached state back to the original state, using joint interpolation
		stages::Connect::GroupPlannerVector planners = { { group, joint_interpolation } };
		auto connect = std::make_unique<stages::Connect>("connect", planners);
		t.add(std::move(connect));
	}

	{  // final state is original state again
		auto fixed = std::make_unique<stages::FixedState>("final state");
		fixed->setState(scene);
		t.add(std::move(fixed));
	}

	return t;
}

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    auto node = rclcpp::Node::make_shared("mtc_tutorial");
    std::thread spinning_thread([node] { rclcpp::spin(node); });

    auto try_publish = [](Task&& task) {
        try {
            if (task.plan())
                task.introspection().publishSolution(*task.solutions().front());
        } catch (const InitStageException& ex) {
            std::cerr << "planning failed with exception\n" << ex << task;
        }
    };

	try_publish(move_through_6_points(node));
	try_publish(move_ellipse(node));
	try_publish(move_figure_eight(node));

    // keep alive for interactive inspection in rviz
    spinning_thread.join();
    return 0;
}
