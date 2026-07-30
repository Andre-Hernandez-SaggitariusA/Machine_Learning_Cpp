#include "activation_functions.hpp"
#include "propagation.hpp"

namespace propagation {

namespace {

constexpr double alpha = 0.01;

inline void forward(Eigen::Ref<const Eigen::MatrixXd> W_current,
		    Eigen::Ref<const Eigen::MatrixXd> b_current,
		    Eigen::Ref<const Eigen::MatrixXd> A_previous,
		    Eigen::Ref<Eigen::MatrixXd> Z_current){
	
	Z_current.noalias() = A_previous * W_current;
	Z_current.rowwise() += b_current.row(0);
}

inline void gradients(Eigen::Ref<const Eigen::MatrixXd> A_previous,
		      Eigen::Ref<const Eigen::MatrixXd> D_current,
		      Eigen::Ref<Eigen::MatrixXd> G_current,
		      Eigen::Ref<Eigen::MatrixXd> B_current){
		      
	const double inv_batch_size = 1.0 / static_cast<double>(A_previous.rows());
	
	G_current.noalias() = inv_batch_size * (A_previous.transpose() * D_current);
	B_current = D_current.colwise().mean();      
}
}

// Sigmoid Propagation

void forward_sigmoid(Eigen::Ref<const Eigen::MatrixXd> W_current,
		     Eigen::Ref<const Eigen::MatrixXd> b_current,
		     Eigen::Ref<const Eigen::MatrixXd> A_previous,
		     Eigen::Ref<Eigen::MatrixXd> A_current){

	// Calculate Z current

	forward(W_current, b_current, A_previous, A_current);
	
	// Sigmoid Function
	
	A_current.array() = 1 / (1 + (-A_current.array()).exp());
}

void back_sigmoid(Eigen::Ref<const Eigen::MatrixXd> W_posterior,
		  Eigen::Ref<const Eigen::MatrixXd> D_posterior,
		  Eigen::Ref<const Eigen::MatrixXd> A_current,
		  Eigen::Ref<const Eigen::MatrixXd> A_previous,
		  Eigen::Ref<Eigen::MatrixXd> D_current,
		  Eigen::Ref<Eigen::MatrixXd> G_current,
		  Eigen::Ref<Eigen::MatrixXd> B_current){
	
	D_current.noalias() = D_posterior * W_posterior.transpose();
	
	// Sigmoid Derivative Function
	
	D_current.array() *= A_current.array() * (1 - A_current.array());
	
	// Calculate gradients
	
	gradients(A_previous, D_current, G_current, B_current);
}

// Leaky ReLu Propagation

void forward_leaky_relu(Eigen::Ref<const Eigen::MatrixXd> W_current,
			Eigen::Ref<const Eigen::MatrixXd> b_current,
			Eigen::Ref<const Eigen::MatrixXd> A_previous,
			Eigen::Ref<Eigen::MatrixXd> A_current){

	// Calculate Z current

	forward(W_current, b_current, A_previous, A_current);
	
	// Leaky ReLu Function
	
	A_current.array() = (A_current.array() > 0.0).select(A_current.array(), alpha * A_current.array());
}

void back_leaky_relu(Eigen::Ref<const Eigen::MatrixXd> W_posterior,
		     Eigen::Ref<const Eigen::MatrixXd> D_posterior,
		     Eigen::Ref<const Eigen::MatrixXd> A_current,
		     Eigen::Ref<const Eigen::MatrixXd> A_previous,
		     Eigen::Ref<Eigen::MatrixXd> D_current,
		     Eigen::Ref<Eigen::MatrixXd> G_current,
		     Eigen::Ref<Eigen::MatrixXd> B_current){
	
	D_current.noalias() = D_posterior * W_posterior.transpose();
	
	// Leaky ReLu Derivative Function
	
	D_current.array() *= (A_current.array() > 0.0).select(A_current.array() * 0.0 + 1.0, A_current.array() * 0.0 + alpha);
	
	// Calculate gradients
	
	gradients(A_previous, D_current, G_current, B_current);
}

// Softmax Propagation

void forward_softmax(Eigen::Ref<const Eigen::MatrixXd> W_current,
		     Eigen::Ref<const Eigen::MatrixXd> b_current,
		     Eigen::Ref<const Eigen::MatrixXd> A_previous,
		     Eigen::Ref<Eigen::MatrixXd> A_current){

	// Calculate Z current

	forward(W_current, b_current, A_previous, A_current);
	
	activation::softmax(A_current, A_current);
}

void back_softmax(Eigen::Ref<const Eigen::MatrixXd> A_current,
		  Eigen::Ref<const Eigen::MatrixXd> A_previous,
		  Eigen::Ref<const Eigen::MatrixXd> A_expected,
		  Eigen::Ref<Eigen::MatrixXd> D_current,
		  Eigen::Ref<Eigen::MatrixXd> G_current,
		  Eigen::Ref<Eigen::MatrixXd> B_current){
	
	D_current.noalias() = A_current - A_expected;
	
	// Calculate gradients
	
	gradients(A_previous, D_current, G_current, B_current);
}

}

