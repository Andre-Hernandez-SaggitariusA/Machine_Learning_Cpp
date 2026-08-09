#include "activation_functions.hpp"
#include "propagation.hpp"

namespace propagation {

namespace {

constexpr float alpha = 0.01f;

inline void forward(Eigen::Ref<const Eigen::MatrixXf> W_current,
		    Eigen::Ref<const Eigen::MatrixXf> b_current,
		    Eigen::Ref<const Eigen::MatrixXf> A_previous,
		    Eigen::Ref<Eigen::MatrixXf> Z_current){
	
	Z_current.noalias() = A_previous * W_current;
	Z_current.rowwise() += b_current.row(0);
}

inline void forward_rnn(Eigen::Ref<const Eigen::MatrixXf> W_current,
			Eigen::Ref<const Eigen::MatrixXf> U_current,
			Eigen::Ref<const Eigen::MatrixXf> b_current,
			Eigen::Ref<const Eigen::MatrixXf> A_previous,
			Eigen::Ref<const Eigen::MatrixXf> A_past,
			Eigen::Ref<Eigen::MatrixXf> Z_current){
			
	Z_current.noalias() = A_previous * W_current;
	Z_current.noalias() += A_past * U_current;
	
	Z_current.rowwise() += b_current.row(0);			
}

inline void forward_rnn_projected(Eigen::Ref<const Eigen::MatriXf> A_projection,
				  Eigen::Ref<const Eigen::MatrixXf> U_current,
				  Eigen::Ref<const Eigen::MatrixXf> b_current,
				  Eigen::Ref<const Eigen::MatrixXf> A_past,
				  Eigen::Ref<const Eigen::MatrixXf> Z_current){

	Z_current.noalias() = A_past * U_current;
	Z_current += A_projection;
	
	Z_current.rowwise() += b_current.row(0);
}

inline void gradients(Eigen::Ref<const Eigen::MatrixXf> A_previous,
		      Eigen::Ref<const Eigen::MatrixXf> D_current,
		      Eigen::Ref<Eigen::MatrixXf> G_current,
		      Eigen::Ref<Eigen::MatrixXf> B_current){
	
	G_current.noalias() = A_previous.transpose() * D_current;
	B_current = D_current.colwise().sum();      
}

inline void gradients_rnn(Eigen::Ref<const Eigen::MatrixXf> A_previous,
			  Eigen::Ref<const Eigen::MatrixXf> A_past,
			  Eigen::Ref<const Eigen::MatrixXf> D_current,
			  Eigen::Ref<Eigen::MatrixXf> G_current,
			  Eigen::Ref<Eigen::MatrixXf> GU_current,
			  Eigen::Ref<Eigen::MatrixXf> B_current){
			  
	G_current.noalias() += A_previous.transpose() * D_current;
	GU_current.noalias() += A_past.transpose() * D_current;
	B_current += D_current.colwise().sum();  
}
}

// Sigmoid Propagation

void forward_sigmoid(Eigen::Ref<const Eigen::MatrixXf> W_current,
		     Eigen::Ref<const Eigen::MatrixXf> b_current,
		     Eigen::Ref<const Eigen::MatrixXf> A_previous,
		     Eigen::Ref<Eigen::MatrixXf> A_current){

	// Calculate Z current

	forward(W_current, b_current, A_previous, A_current);
	
	// Sigmoid Function
	
	activation::sigmoid(A_current, A_current);
}

void back_sigmoid(Eigen::Ref<const Eigen::MatrixXf> W_posterior,
		  Eigen::Ref<const Eigen::MatrixXf> D_posterior,
		  Eigen::Ref<const Eigen::MatrixXf> A_current,
		  Eigen::Ref<const Eigen::MatrixXf> A_previous,
		  Eigen::Ref<Eigen::MatrixXf> D_current,
		  Eigen::Ref<Eigen::MatrixXf> G_current,
		  Eigen::Ref<Eigen::MatrixXf> B_current){
	
	D_current.noalias() = D_posterior * W_posterior.transpose();
	
	// Sigmoid Derivative Function
	
	D_current.array() *= A_current.array() * (1 - A_current.array());
	
	// Calculate gradients
	
	gradients(A_previous, D_current, G_current, B_current);
}

// Leaky ReLu Propagation

void forward_leaky_relu(Eigen::Ref<const Eigen::MatrixXf> W_current,
			Eigen::Ref<const Eigen::MatrixXf> b_current,
			Eigen::Ref<const Eigen::MatrixXf> A_previous,
			Eigen::Ref<Eigen::MatrixXf> A_current){

	// Calculate Z current

	forward(W_current, b_current, A_previous, A_current);
	
	// Leaky ReLu Function
	
	activation::leaky_relu(A_current, A_current, alpha);
}

void back_leaky_relu(Eigen::Ref<const Eigen::MatrixXf> W_posterior,
		     Eigen::Ref<const Eigen::MatrixXf> D_posterior,
		     Eigen::Ref<const Eigen::MatrixXf> A_current,
		     Eigen::Ref<const Eigen::MatrixXf> A_previous,
		     Eigen::Ref<Eigen::MatrixXf> D_current,
		     Eigen::Ref<Eigen::MatrixXf> G_current,
		     Eigen::Ref<Eigen::MatrixXf> B_current){
	
	D_current.noalias() = D_posterior * W_posterior.transpose();
	
	// Leaky ReLu Derivative Function
	
	D_current.array() *= (A_current.array() > 0.0f).cast<float>() * (1.0f - alpha) + alpha);
	
	// Calculate Gradients
	
	gradients(A_previous, D_current, G_current, B_current);
}

// Tanh Propagation

void forward_tanh_rnn(Eigen::Ref<const Eigen::MatrixXf> W_current,
		      Eigen::Ref<const Eigen::MatrixXf> U_current,
		      Eigen::Ref<const Eigen::MatrixXf> b_current,
		      Eigen::Ref<const Eigen::MatrixXf> A_previous,
		      Eigen::Ref<const Eigen::MatrixXf> A_past,
		      Eigen::Ref<Eigen::MatrixXf> A_current){
		
	// Calculate Z current
	
	forward_rnn(W_current, U_current, b_current, A_previous, A_past, A_current);
	
	// Tanh Function
	
	activation::tanh(A_current, A_current);    
}

void forward_tanh_rnn_projected(Eigen::Ref<const Eigen::MatrixXf> A_projection,
		      		Eigen::Ref<const Eigen::MatrixXf> U_current,
		      		Eigen::Ref<const Eigen::MatrixXf> b_current,
		      		Eigen::Ref<const Eigen::MatrixXf> A_past,
		      		Eigen::Ref<Eigen::MatrixXf> A_current){
		
	// Calculate Z current
	
	forward_rnn_projected(W_current, U_current, b_current, A_previous, A_past, A_current);
	
	// Tanh Function
	
	activation::tanh(A_current, A_current);    
}

void back_tanh_rnn(Eigen::Ref<const Eigen::MatrixXf> W_posterior,
		   Eigen::Ref<const Eigen::MatrixXf> U_current,
		   Eigen::Ref<const Eigen::MatrixXf> D_posterior,
		   Eigen::Ref<const Eigen::MatrixXf> D_future,
		   Eigen::Ref<const Eigen::MatrixXf> A_current,
		   Eigen::Ref<const Eigen::MatrixXf> A_previous,
		   Eigen::Ref<const Eigen::MatrixXf> A_past,
		   Eigen::Ref<Eigen::MatrixXf> D_current,
		   Eigen::Ref<Eigen::MatrixXf> G_current,
		   Eigen::Ref<Eigen::MatrixXf> GU_current,
		   Eigen::Ref<Eigen::MatrixXf> B_current){
		   
	D_current.noalias() = D_posterior * W_posterior.transpose();
	D_current.noalias() += D_future * U_current.transpose();
	
	// Tanh Derivative Function
	
	D_current.array() *= 1.0f - A_current.array().square();
	
	// Calculate Gradients
	
	gradients_rnn(A_previous, A_past, D_current, G_current, GU_current, B_current);
}		   

// Softmax Propagation

void forward_softmax(Eigen::Ref<const Eigen::MatrixXf> W_current,
		     Eigen::Ref<const Eigen::MatrixXf> b_current,
		     Eigen::Ref<const Eigen::MatrixXf> A_previous,
		     Eigen::Ref<Eigen::MatrixXf> A_current){

	// Calculate Z current

	forward(W_current, b_current, A_previous, A_current);
	
	// Softmax Function
	
	activation::softmax(A_current, A_current);
}

void back_softmax(Eigen::Ref<const Eigen::MatrixXf> A_current,
		  Eigen::Ref<const Eigen::MatrixXf> A_previous,
		  Eigen::Ref<const Eigen::MatrixXf> A_expected,
		  Eigen::Ref<Eigen::MatrixXf> D_current,
		  Eigen::Ref<Eigen::MatrixXf> G_current,
		  Eigen::Ref<Eigen::MatrixXf> B_current){
	
	D_current = A_current - A_expected;
	
	// Calculate gradients
	
	gradients(A_previous, D_current, G_current, B_current);
}

// Lineal Propagation

void forward_lineal(Eigen::Ref<const Eigen::MatrixXf> W_current,
		    Eigen::Ref<const Eigen::MatrixXf> b_current,
		    Eigen::Ref<const Eigen::MatrixXf> A_previous,
		    Eigen::Ref<Eigen::MatrixXf> A_current){
		    
	A_current.noalias() = A_previous * W_current;
	A_current.rowwise() += b_current.row(0);    		    
}

void back_lineal(Eigen::Ref<const Eigen::MatrixXf> A_current,
		 Eigen::Ref<const Eigen::MatrixXf> A_previous,
		 Eigen::Ref<const Eigen::MatrixXf> A_expected,
		 Eigen::Ref<Eigen::MatrixXf> D_current,
		 Eigen::Ref<Eigen::MatrixXf> G_current,
		 Eigen::Ref<Eigen::MatrixXf> B_current){
		
	D_current = 2.0f * (A_current - A_expected);
	
	// Calculate Gradients
	
	gradients(A_previous, D_current, G_current, B_current);
}
}

