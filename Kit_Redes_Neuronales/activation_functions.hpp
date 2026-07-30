#pragma once
#include <Eigen/Dense>
#include <cmath>

namespace activation {

// Sigmoid Function
void sigmoid(Eigen::Ref<const Eigen::MatrixXd> Z,
	     Eigen::Ref<Eigen::MatrixXd> A);
void sigmoid_derivative(Eigen::Ref<const Eigen::MatrixXd> A,
			Eigen::Ref<Eigen::MatrixXd> Z_derivative);

// Leaky ReLu Function
void leaky_relu(Eigen::Ref<const Eigen::MatrixXd> Z,
		Eigen::Ref<Eigen::MatrixXd> A,
		double alpha);
void leaky_relu_derivative(Eigen::Ref<const Eigen::MatrixXd> Z,
			   Eigen::Ref<Eigen::MatrixXd> Z_derivative,
			   double alpha);

// Softmax Function
void softmax(Eigen::Ref<const Eigen::MatrixXd> Z,
	     Eigen::Ref<Eigen::MatrixXd> A);

}
