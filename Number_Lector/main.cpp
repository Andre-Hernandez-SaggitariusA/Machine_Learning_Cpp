// Compilation:
// g++ -std=c++17 -O3 -march=native -DNDEBUG -flto=auto -ffast-math -fopenmp -I /usr/include/eigen3 main.cpp ../Kit_Redes_Neuronales/*.cpp -o programa

// Already Includes: cmath, Eigen/Dense, tuple, random

#include "../Kit_Redes_Neuronales/propagation.hpp"
#include "../Kit_Redes_Neuronales/initializers.hpp"
#include <omp.h>
#include <vector>
#include <numeric>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>


int main(){
	
	// Generate Random rd
	std::random_device rd;
	static std::mt19937 gen(rd());
	
	// Get DataSet Information
	
	auto start_dataset = std::chrono::high_resolution_clock::now();
	
	std::string archive_name = "train.csv";
	std::ifstream archive(archive_name);
	
	if (!archive.is_open()){
		
		std::cout << "Error" << std::endl;
		return 1;
	}
	
	std::string line;
	
	std::getline(archive, line);
	
	std::vector<std::vector<double>> data_rows;
	
	while (std::getline(archive, line)){
		
		if (line.empty()) continue;
		
			std::stringstream ss(line);
			std::string data;
			std::vector<double> row;
			
			while (std::getline(ss, data, ',')){
			
				if (!data.empty()){
					
					row.push_back(std::stod(data));
				}
			}
			
			if (row.size() == 785){
				
				data_rows.push_back(row);
			}
	}
	archive.close();
	
	int number_rows = data_rows.size();
	Eigen::MatrixXf dataset(number_rows, 785);
	
	for (int i = 0; i < number_rows; i++){
		for (int j = 0; j < 785; j++){
			
			dataset(i, j) = data_rows[i][j];		
		}
	}
	
	Eigen::MatrixXf samples = dataset(Eigen::indexing::all, Eigen::seqN(0, 784));
	Eigen::MatrixXf answers = dataset(Eigen::indexing::all, Eigen::seqN(784, 1));
	
	auto finish_dataset = std::chrono::high_resolution_clock::now();
	
	std::chrono::duration<double, std::ratio<1>> duration_dataset = finish_dataset - start_dataset;
	
	std::cout << "DataSet Time: " << duration_dataset.count() << " s" << std::endl;
	
	// Define Number of Threads for Paralelization
	
	omp_set_dynamic(0);
	Eigen::setNbThreads(0);
	
	// Define Number of Neurons per Layer
	
	int input = 784;
	int layer_1 = 128;
	int layer_2 = 64;
	int output = 10;
	
	// Define Number of Epochs
	
	int epochs = 30;
	
	// Define Total of Samples
	
	int number_samples = samples.rows();
	
	// Define Batch Size
	
	int batch_size = 32;
	
	// Define Learning Parameters
	
	double learning_rate_base = 0.001;
	double learning_rate = learning_rate_base * std::sqrt(batch_size);
	
	// Define Data Empty Lists
	
	std::vector<int> hits;
	std::vector<int> misses;
	std::vector<double> costs;
	
	// Initialize Weights and bias
	
	auto [W1, b1] = init::init_he(input, layer_1);
	auto [W2, b2] = init::init_he(layer_1, layer_2);
	auto [W3, b3] = init::init_xavier(layer_2, output);
	
	// Initialize Indices Vector
	
	std::vector<int> indices(number_samples);
	std::iota(indices.begin(), indices.end(), 0);
	
	// Initialize Buffers
	
	Eigen::MatrixXf samples_batch_buffer(batch_size, input);
	Eigen::MatrixXf A_expected_buffer = Eigen::MatrixXf::Zero(batch_size, output);
	
	// Initialize Calculation Buffers
	
	Eigen::MatrixXf A1_buffer(batch_size, layer_1);
	Eigen::MatrixXf A2_buffer(batch_size, layer_2);
	Eigen::MatrixXf A3_buffer(batch_size, output);

	Eigen::MatrixXf D1_buffer(batch_size, layer_1);
	Eigen::MatrixXf D2_buffer(batch_size, layer_2);
	Eigen::MatrixXf D3_buffer(batch_size, output);

	Eigen::MatrixXf G1(input, layer_1);
	Eigen::MatrixXf G2(layer_1, layer_2);
	Eigen::MatrixXf G3(layer_2, output);
	
	Eigen::MatrixXf B1(1, layer_1);
	Eigen::MatrixXf B2(1, layer_2);
	Eigen::MatrixXf B3(1, output);
	
	// Start Training
	
	auto start_time = std::chrono::high_resolution_clock::now();
	
	for (int epoch = 0; epoch < epochs; epoch++){
	
		auto start_epoch = std::chrono::high_resolution_clock::now();
	
		int hit = 0;
		int miss = 0;
		double cost = 0.0;
		
		std::shuffle(indices.begin(), indices.end(), gen);
		
		for (int indice = 0; indice < number_samples; indice += batch_size){
		
			int current_batch_size = std::min(batch_size, number_samples - indice);
			
			// Define current batch size for buffers
			
			auto samples_batch = samples_batch_buffer.topRows(current_batch_size);
			auto A_expected = A_expected_buffer.topRows(current_batch_size);
			
			auto A1 = A1_buffer.topRows(current_batch_size);
			auto A2 = A2_buffer.topRows(current_batch_size);
			auto A3 = A3_buffer.topRows(current_batch_size);
		
			auto D1 = D1_buffer.topRows(current_batch_size);
			auto D2 = D2_buffer.topRows(current_batch_size);
			auto D3 = D3_buffer.topRows(current_batch_size);
		
		
			#pragma omp parallel for
			for (int i = 0; i < current_batch_size; i++){
			
				samples_batch.row(i) = samples.row(indices[indice + i]);
			}
			
			A_expected.setZero();
			
			#pragma omp parallel for
			for (int i = 0; i < current_batch_size; i++){
			
				int original_indice = indices[indice + i];
				int one_hot = static_cast<int>(answers(original_indice, 0));
				
				A_expected(i, one_hot) = 1.0;
			}
			
			// Forward Propagation
			
			// Input - Layer 1
			
			propagation::forward_leaky_relu(W1, b1, samples_batch, A1);
			
			// Layer 1 - Layer 2
			
			propagation::forward_leaky_relu(W2, b2, A1, A2);
			
			// Layer 2 - Layer 3
			
			propagation::forward_softmax(W3, b3, A2, A3);
			
			// Loss Calculation
			
			double loss = -(A_expected.array() * A3.array().log()).sum();
			cost += loss;
			
			// Back Propagation
			
			// Layer 3 - Layer 2
			
			propagation::back_softmax(A3, A2, A_expected, D3, G3, B3);
			
			// Layer 2 - Layer 1
			
			propagation::back_leaky_relu(W3, D3, A2, A1, D2, G2, B2);
			
			// Layer 1 - Input
			
			propagation::back_leaky_relu(W2, D2, A1, samples_batch, D1, G1, B1);			
			
			// Update Weights and bias
			
			W1 -= learning_rate * G1;
			W2 -= learning_rate * G2;
			W3 -= learning_rate * G3;
			
			b1 -= learning_rate * B1;
			b2 -= learning_rate * B2;
			b3 -= learning_rate * B3;
			
			// Prediction Calculation
			
			Eigen::VectorXi prediction(current_batch_size);
			
			for (int i = 0; i < current_batch_size; i++){
			
				A3.row(i).maxCoeff(&prediction(i));
			}
			
			int hit_batch = 0;
			
			for (int i = 0; i < current_batch_size; i++){
				
				int original_indice = indices[indice + i];
				
				if (prediction(i) == static_cast<int>(answers(original_indice, 0))){
					
					hit_batch++;
				}
			}
			
			hit += hit_batch;
			miss += (current_batch_size - hit_batch);
		}
		
		hits.push_back(hit);
		misses.push_back(miss);
		costs.push_back(cost / number_samples);
		
		auto finish_epoch = std::chrono::high_resolution_clock::now();
		
		std::chrono::duration<double, std::ratio<1>> duration_epoch = finish_epoch - start_epoch;
		
		std::cout << "Epoch: " << epoch + 1 << std::endl;
		std::cout << "Hits: " << hit << std::endl;
		std::cout << "Misses: " << miss << std::endl;
		std::cout << "Cost: " << cost / number_samples << std::endl;
		std::cout << "Trainig Time: " << duration_epoch.count() << " s" << std::endl;
	}
	
	auto finish_time = std::chrono::high_resolution_clock::now();
	
	std::chrono::duration<double, std::ratio<1>> duration = finish_time - start_time;
	
	std::cout << "Trainig Time: " << duration.count() << " s" << std::endl;
	
	return 0;
}



