#pragma once
#include <Eigen/Dense>
#include <cmath>
#include <tuple>

namespace propagation {

// Sigmoid Propagation
void forward_sigmoid(Eigen::Ref<const Eigen::MatrixXf> W_current,
		     Eigen::Ref<const Eigen::MatrixXf> b_current,
		     Eigen::Ref<const Eigen::MatrixXf> A_previous,
		     Eigen::Ref<Eigen::MatrixXf> A_current);
void back_sigmoid(Eigen::Ref<const Eigen::MatrixXf> W_posterior,
		  Eigen::Ref<const Eigen::MatrixXf> D_posterior,
		  Eigen::Ref<const Eigen::MatrixXf> A_current,
		  Eigen::Ref<const Eigen::MatrixXf> A_previous,
		  Eigen::Ref<Eigen::MatrixXf> D_current,
		  Eigen::Ref<Eigen::MatrixXf> G_current,
		  Eigen::Ref<Eigen::MatrixXf> B_current);

// Leaky ReLu Propagation
void forward_leaky_relu(Eigen::Ref<const Eigen::MatrixXf> W_current,
			Eigen::Ref<const Eigen::MatrixXf> b_current,
			Eigen::Ref<const Eigen::MatrixXf> A_previous,
			Eigen::Ref<Eigen::MatrixXf> A_current);
void back_leaky_relu(Eigen::Ref<const Eigen::MatrixXf> W_posterior,
		     Eigen::Ref<const Eigen::MatrixXf> D_posterior,
		     Eigen::Ref<const Eigen::MatrixXf> A_current,
		     Eigen::Ref<const Eigen::MatrixXf> A_previous,
		     Eigen::Ref<Eigen::MatrixXf> D_current,
		     Eigen::Ref<Eigen::MatrixXf> G_current,
		     Eigen::Ref<Eigen::MatrixXf> B_current);

// Tanh Propagation RNN
void forward_tanh_rnn(Eigen::Ref<const Eigen::MatrixXf> W_current,
		      Eigen::Ref<const Eigen::MatrixXf> U_current,
		      Eigen::Ref<const Eigen::MatrixXf> b_current,
		      Eigen::Ref<const Eigen::MatrixXf> A_previous,
		      Eigen::Ref<const Eigen::MatrixXf> A_past,
		      Eigen::Ref<Eigen::MatrixXf> A_current);
void forward_tanh_rnn_projected(Eigen::Ref<const Eigen::MatrixXf> A_projection,
		      		Eigen::Ref<const Eigen::MatrixXf> U_current,
		      		Eigen::Ref<const Eigen::MatrixXf> b_current,
		      		Eigen::Ref<const Eigen::MatrixXf> A_past,
		      		Eigen::Ref<Eigen::MatrixXf> A_current);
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
		   Eigen::Ref<Eigen::MatrixXf> B_current);
									      
// Softmax Propagation
void forward_softmax(Eigen::Ref<const Eigen::MatrixXf> W_current,
		     Eigen::Ref<const Eigen::MatrixXf> b_current,
		     Eigen::Ref<const Eigen::MatrixXf> A_previous,
		     Eigen::Ref<Eigen::MatrixXf> A_current);
void back_softmax(Eigen::Ref<const Eigen::MatrixXf> A_current,
		  Eigen::Ref<const Eigen::MatrixXf> A_previous,
		  Eigen::Ref<const Eigen::MatrixXf> A_expected,
		  Eigen::Ref<Eigen::MatrixXf> D_current,
		  Eigen::Ref<Eigen::MatrixXf> G_current,
		  Eigen::Ref<Eigen::MatrixXf> B_current);
		  
// Lineal Propagation
void forward_lineal(Eigen::Ref<const Eigen::MatrixXf> W_current,
		    Eigen::Ref<const Eigen::MatrixXf> b_current,
		    Eigen::Ref<const Eigen::MatrixXf> A_previous,
		    Eigen::Ref<Eigen::MatrixXf> A_current);
void back_lineal(Eigen::Ref<const Eigen::MatrixXf> A_current,
		 Eigen::Ref<const Eigen::MatrixXf> A_previous,
		 Eigen::Ref<const Eigen::MatrixXf> A_expected,
		 Eigen::Ref<Eigen::MatrixXf> D_current,
		 Eigen::Ref<Eigen::MatrixXf> G_current,
		 Eigen::Ref<Eigen::MatrixXf> B_current);
		  
}


