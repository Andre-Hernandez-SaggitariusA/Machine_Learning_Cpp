#include "initializers.hpp"

namespace init {

// Random Gen Setup

std::random_device rd;
static std::mt19937 gen(rd());

// Uniform Initializer

std::tuple<Eigen::MatrixXd, Eigen::MatrixXd> init_uniform(int number_entries, int number_exits){
	
	double limit = 0.1;
	
	std::uniform_real_distribution<double> dis(-limit, limit);
	
	Eigen::MatrixXd W(number_entries, number_exits);
	
	for (int i = 0; i < W.rows(); i++){
		for (int j = 0; j < W.cols(); j++){
			
			W(i, j) = dis(gen);
		}
	}
	
	Eigen::MatrixXd b = Eigen::MatrixXd::Zero(1, number_exits);
	
	return std::make_tuple(W, b);
}

// He Uniform Initializer

std::tuple<Eigen::MatrixXd, Eigen::MatrixXd> init_he(int number_entries, int number_exits){
	
	double limit = std::sqrt(6.0 / number_entries);
	
	std::uniform_real_distribution<double> dis(-limit, limit);
	
	Eigen::MatrixXd W(number_entries, number_exits);
	
	for (int i = 0; i < W.rows(); i++){
		for (int j = 0; j < W.cols(); j++){
			
			W(i, j) = dis(gen);
		}
	}
	
	Eigen::MatrixXd b = Eigen::MatrixXd::Zero(1, number_exits);
	
	return std::make_tuple(W, b);
}

// Xavier Uniform Initializer

std::tuple<Eigen::MatrixXd, Eigen::MatrixXd> init_xavier(int number_entries, int number_exits){
	
	double limit = std::sqrt(6.0 / (number_entries + number_exits));
	
	std::uniform_real_distribution<double> dis(-limit, limit);
	
	Eigen::MatrixXd W(number_entries, number_exits);
	
	for (int i = 0; i < W.rows(); i++){
		for (int j = 0; j < W.cols(); j++){
			
			W(i, j) = dis(gen);
		}
	}
	
	Eigen::MatrixXd b = Eigen::MatrixXd::Zero(1, number_exits);
	
	return std::make_tuple(W, b);
}

}
