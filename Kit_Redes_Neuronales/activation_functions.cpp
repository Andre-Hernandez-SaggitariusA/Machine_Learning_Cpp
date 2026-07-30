#include "activation_functions.hpp"

namespace activation {

// Sigmoid Function

void sigmoid(Eigen::Ref<const Eigen::MatrixXd> Z,
	     Eigen::Ref<Eigen::MatrixXd> A){
	
	A.array() = 1 / (1 + (-Z.array()).exp());
}

void sigmoid_derivative(Eigen::Ref<const Eigen::MatrixXd> A,
			Eigen::Ref<Eigen::MatrixXd> Z_derivative){
	
	Z_derivative.array() = A.array() * (1 - A.array());
}

// Leaky ReLu Function

void leaky_relu(Eigen::Ref<const Eigen::MatrixXd> Z,
		Eigen::Ref<Eigen::MatrixXd> A,
		double alpha){

	A.array() = (Z.array() > 0.0).select(Z.array(), alpha * Z.array());
}

void leaky_relu_derivative(Eigen::Ref<const Eigen::MatrixXd> Z,
			   Eigen::Ref<Eigen::MatrixXd> Z_derivative,
			   double alpha){
	
	Z_derivative.array() = (Z.array() > 0.0).select(Z.array() * 0.0 + 1.0, Z.array() * 0.0 + alpha);
}

// Softmax Function

void softmax(Eigen::Ref<const Eigen::MatrixXd> Z,
	     Eigen::Ref<Eigen::MatrixXd> A){
	
	Eigen::VectorXd row(Z.rows());
	
	row = Z.rowwise().maxCoeff();
	
	A.array() = (Z.colwise() - row).array().exp();
	
	row = A.rowwise().sum();
	
	A.array().colwise() /= row.array();
}

}
