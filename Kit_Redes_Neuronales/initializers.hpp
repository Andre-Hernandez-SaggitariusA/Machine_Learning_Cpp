#pragma once
#include <Eigen/Dense>
#include <cmath>
#include <tuple>
#include <random>

namespace init {

// Uniform Initializer
std::tuple<Eigen::MatrixXd, Eigen::MatrixXd> init_uniform(int number_entries, int number_exits);

// He Uniform Initializer
std::tuple<Eigen::MatrixXd, Eigen::MatrixXd> init_he(int number_entries, int number_exits);

// Xavier Uniform Initializer
std::tuple<Eigen::MatrixXd, Eigen::MatrixXd> init_xavier(int number_entries, int number_exits);

}
