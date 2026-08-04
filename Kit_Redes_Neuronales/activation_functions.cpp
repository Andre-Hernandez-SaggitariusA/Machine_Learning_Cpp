#include "activation_functions.hpp"

namespace activation {

// Sigmoid Function

void sigmoid(Eigen::Ref<const Eigen::MatrixXf> Z,
	     Eigen::Ref<Eigen::MatrixXf> A){
	
	A.array() = 1 / (1 + (-Z.array()).exp());
}

void sigmoid_derivative(Eigen::Ref<const Eigen::MatrixXf> A,
			Eigen::Ref<Eigen::MatrixXf> Z_derivative){
	
	Z_derivative.array() = A.array() * (1 - A.array());
}

// Leaky ReLu Function

void leaky_relu(Eigen::Ref<const Eigen::MatrixXf> Z,
		Eigen::Ref<Eigen::MatrixXf> A,
		double alpha){

	A.array() = (Z.array() > 0.0).select(Z.array(), alpha * Z.array());
}

void leaky_relu_derivative(Eigen::Ref<const Eigen::MatrixXf> A,
			   Eigen::Ref<Eigen::MatrixXf> Z_derivative,
			   double alpha){
	
	Z_derivative.array() = (A.array() > 0.0).select(A.array() * 0.0 + 1.0, A.array() * 0.0 + alpha);
}

// Tanh Function

void tanh(Eigen::Ref<const Eigen::MatrixXf> Z,
	  Eigen::Ref<Eigen::MatrixXf> A){
	  
	A.array() = Z.array().tanh();
}

void tanh_derivative(Eigen::Ref<const Eigen::MatrixXf> A,
		     Eigen::Ref<Eigen::MatrixXf> Z_derivative){
		     
	Z_derivative.array() = 1.0f - A.array().square();		     
}

// Softmax Function

void softmax(Eigen::Ref<const Eigen::MatrixXf> Z,
	     Eigen::Ref<Eigen::MatrixXf> A){
	
	Eigen::VectorXf row(Z.rows());
	
	row = Z.rowwise().maxCoeff();
	
	A.array() = (Z.colwise() - row).array().exp();
	
	row = A.rowwise().sum();
	
	A.array().colwise() /= row.array();
}

}
