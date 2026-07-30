#pragma once
#include <Eigen/Dense>
#include <cmath>
#include <tuple>

namespace propagation {

// Sigmoid Propagation
void forward_sigmoid(const Eigen::MatrixXd& W_current,
		     const Eigen::MatrixXd& b_current,
		     const Eigen::MatrixXd& A_previous,
		     Eigen::MatrixXd& A_current);
void back_sigmoid(Eigen::Ref<const Eigen::MatrixXd> W_posterior,
		  Eigen::Ref<const Eigen::MatrixXd> D_posterior,
		  Eigen::Ref<const Eigen::MatrixXd> A_current,
		  Eigen::Ref<const Eigen::MatrixXd> A_previous,
		  Eigen::Ref<Eigen::MatrixXd> D_current,
		  Eigen::Ref<Eigen::MatrixXd> G_current,
		  Eigen::Ref<Eigen::MatrixXd> B_current);

// Leaky ReLu Propagation
void forward_leaky_relu(Eigen::Ref<const Eigen::MatrixXd> W_current,
			Eigen::Ref<const Eigen::MatrixXd> b_current,
			Eigen::Ref<const Eigen::MatrixXd> A_previous,
			Eigen::Ref<Eigen::MatrixXd> A_current);
void back_leaky_relu(Eigen::Ref<const Eigen::MatrixXd> W_posterior,
		     Eigen::Ref<const Eigen::MatrixXd> D_posterior,
		     Eigen::Ref<const Eigen::MatrixXd> A_current,
		     Eigen::Ref<const Eigen::MatrixXd> A_previous,
		     Eigen::Ref<Eigen::MatrixXd> D_current,
		     Eigen::Ref<Eigen::MatrixXd> G_current,
		     Eigen::Ref<Eigen::MatrixXd> B_current);
									      
// Softmax Propagation
void forward_softmax(Eigen::Ref<const Eigen::MatrixXd> W_current,
		     Eigen::Ref<const Eigen::MatrixXd> b_current,
		     Eigen::Ref<const Eigen::MatrixXd> A_previous,
		     Eigen::Ref<Eigen::MatrixXd> A_current);
void back_softmax(Eigen::Ref<const Eigen::MatrixXd> A_current,
		  Eigen::Ref<const Eigen::MatrixXd> A_previous,
		  Eigen::Ref<const Eigen::MatrixXd> A_expected,
		  Eigen::Ref<Eigen::MatrixXd> D_current,
		  Eigen::Ref<Eigen::MatrixXd> G_current,
		  Eigen::Ref<Eigen::MatrixXd> B_current);

}


