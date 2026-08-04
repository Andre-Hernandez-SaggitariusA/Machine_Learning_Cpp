#pragma once
#include <Eigen/Dense>
#include <cmath>

namespace activation {

// Sigmoid Function
void sigmoid(Eigen::Ref<const Eigen::MatrixXf> Z,
	     Eigen::Ref<Eigen::MatrixXf> A);
void sigmoid_derivative(Eigen::Ref<const Eigen::MatrixXf> A,
			Eigen::Ref<Eigen::MatrixXf> Z_derivative);

// Leaky ReLu Function
void leaky_relu(Eigen::Ref<const Eigen::MatrixXf> Z,
		Eigen::Ref<Eigen::MatrixXf> A,
		double alpha);
void leaky_relu_derivative(Eigen::Ref<const Eigen::MatrixXf> Z,
			   Eigen::Ref<Eigen::MatrixXf> Z_derivative,
			   double alpha);

// Tanh Function
void tanh(Eigen::Ref<const Eigen::MatrixXf> Z,
	  Eigen::Ref<Eigen::MatrixXf> A);
void tanh_derivative(Eigen::Ref<const Eigen::MatrixXf> A,
		     Eigen::Ref<Eigen::MatrixXf> Z_derivative);

// Softmax Function
void softmax(Eigen::Ref<const Eigen::MatrixXf> Z,
	     Eigen::Ref<Eigen::MatrixXf> A);

}
