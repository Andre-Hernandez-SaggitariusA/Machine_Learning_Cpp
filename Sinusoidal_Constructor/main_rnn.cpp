// Compilation:
// g++ -std=c++17 -O3 -march=native -DNDEBUG -flto=auto -ffast-math -fopenmp -I /usr/include/eigen3  main_rnn.cpp ../Kit_Redes_Neuronales/*.cpp -o programa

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

int main(){

	constexpr float pi = 3.14159265358979323846f;

	// Generate rd Generator
	
	std::mt19937 generator(42);
	std::uniform_real_distribution<float> phase_dist(0.0f, 2.0f * pi);
	std::uniform_real_distribution<float> noise(-0.0005f, 0.0005f);
	std::uniform_real_distribution<float> multy_val(0.0f, 1.0f);
	std::uniform_real_distribution<float> multx_val(0.0f, 2.0f);
	
	// Create DataSet
	
	int time_steps = 50;
	int number_samples = 500000;
	float dx = 0.05f;
	
	Eigen::MatrixXf samples(number_samples, time_steps);
	Eigen::MatrixXf answers(number_samples, 1);
	
	#pragma omp parallel for
	for (int i = 0; i < number_samples; i++){
	
		float phase = phase_dist(generator);
		float multy = multy_val(generator);
		float multx = multx_val(generator);
		
		for (int t = 0; t < time_steps; t++){
		
			float x = t * dx;
			samples(i, t) = std::sin(x + phase) + noise(generator);
		}
		
		float xf = time_steps * dx;
		answers(i, 0) = std::sin(xf + phase);
	}
	
	// Define Number of Threads for Paralelization
	
	omp_set_dynamic(0);
	omp_set_num_threads(1);

	Eigen::setNbThreads(omp_get_num_procs());
	
	// Define Number of Neurons per Layer
	
	int input = 1;
	int layer_1 = 16;
	int layer_2 = 8;
	int output = 1;
	
	// Initialize Weights and bias
	
	auto [W1, b1] = init::init_xavier(input, layer_1);
	auto [U1, unused_b1] = init::init_xavier(layer_1, layer_1);
	auto [W2, b2] = init::init_xavier(layer_1, layer_2);
	auto [U2, unused_b2] = init::init_xavier(layer_2, layer_2);
	auto [W3, b3] = init::init_xavier(layer_2, output);
	
	// Define Number of Epochs
	
	int epochs = 200;
	
	// Define Batch Size
	
	int batch_size = 512;
	
	// Define Learning Parameters
	
	float learning_rate_base = 0.001f;
	float learning_rate = learning_rate_base; //* std::sqrt(batch_size);
	
	// Define Data Empty Lists
	
	std::vector<double> costs;
	
	// Initialize Indices Vector
	
	std::vector<int> indices(number_samples);
	std::iota(indices.begin(), indices.end(), 0);
	
	// Initialize Buffers
	
	Eigen::MatrixXf samples_batch_buffer(batch_size, input*time_steps);
	Eigen::MatrixXf A_expected_buffer(batch_size, output);
	
	// Initialize Calculation Buffers

	Eigen::MatrixXf A3_buffer(batch_size, output);
	Eigen::MatrixXf D3_buffer(batch_size, output);

	Eigen::MatrixXf G1(input, layer_1);
	Eigen::MatrixXf G2(layer_1, layer_2);
	Eigen::MatrixXf G3(layer_2, output);
	
	Eigen::MatrixXf GU1(layer_1, layer_1);
	Eigen::MatrixXf GU2(layer_2, layer_2);
	
	Eigen::MatrixXf B1(1, layer_1);
	Eigen::MatrixXf B2(1, layer_2);
	Eigen::MatrixXf B3(1, output);
	
	Eigen::MatrixXf D1_future_buffer(batch_size, layer_1);
	Eigen::MatrixXf D2_future_buffer(batch_size, layer_2);
	
	Eigen::MatrixXf D1_current_buffer(batch_size, layer_1);
	Eigen::MatrixXf D2_current_buffer(batch_size, layer_2);
	
	Eigen::MatrixXf D_output_t_buffer(batch_size, output);
	
	std::vector<Eigen::MatrixXf> H1_buffer;
	std::vector<Eigen::MatrixXf> H2_buffer;

	H1_buffer.reserve(time_steps + 1);
	H2_buffer.reserve(time_steps + 1);

	for (int t = 0; t <= time_steps; ++t){
	
		H1_buffer.emplace_back(batch_size, layer_1);
    		H2_buffer.emplace_back(batch_size, layer_2);
	}
	
	// Start Training
	
	for (int epoch = 0; epoch < epochs; epoch++){
	
		double cost = 0.0;
		
		std::shuffle(indices.begin(), indices.end(), generator);
	
		for (int indice = 0; indice < number_samples; indice += batch_size){
		
			int current_batch_size = std::min(batch_size, number_samples - indice);
			
			// Define current batch size for buffers
			
			auto samples_batch = samples_batch_buffer.topRows(current_batch_size);
			auto A_expected = A_expected_buffer.topRows(current_batch_size);
			
			auto A3 = A3_buffer.topRows(current_batch_size);
			auto D3 = D3_buffer.topRows(current_batch_size);
		
			auto D1_future = D1_future_buffer.topRows(current_batch_size);
			auto D2_future = D2_future_buffer.topRows(current_batch_size);
			
			auto D1_current = D1_current_buffer.topRows(current_batch_size);
			auto D2_current = D2_current_buffer.topRows(current_batch_size);
			
			auto D_output_t = D_output_t_buffer.topRows(current_batch_size);
			
			#pragma omp parallel for
			for (int i = 0; i < current_batch_size; i++){
			
				samples_batch.row(i) = samples.row(indices[indice + i]);
				A_expected(i, 0) = answers(indices[indice + i], 0);
			}
			
			H1_buffer[0].topRows(current_batch_size).setZero();
			H2_buffer[0].topRows(current_batch_size).setZero();
			
			// Forward Propagation
			
			for (int t = 0; t < time_steps; t++){
			
				// Define Pixels to Evaluate
				
				auto X_t = samples_batch.middleCols(t * input, input);
				
				// Define H buffers
				
				auto H1_past = H1_buffer[t].topRows(current_batch_size);
				auto H2_past = H2_buffer[t].topRows(current_batch_size);
				
				auto H1_current = H1_buffer[t+1].topRows(current_batch_size);
				auto H2_current = H2_buffer[t+1].topRows(current_batch_size);
				
				// Input - Layer 1
				
				propagation::forward_tanh_rnn(W1, U1, b1, X_t, H1_past, H1_current);
				
				// Input - Layer 2
				
				propagation::forward_tanh_rnn(W2, U2, b2, H1_current, H2_past, H2_current);
			}
			
			auto H2_final = H2_buffer[time_steps].topRows(current_batch_size);
			
			// Layer 2 - Layer 3
			
			propagation::forward_lineal(W3, b3, H2_final, A3);
			
			// Loss Calculation
			
			double batch_loss = (A3 - A_expected).squaredNorm();
			cost += batch_loss;
			
			// Back Propagation
			
			// Layer 3 - Layer 2
			
			propagation::back_lineal(A3, H2_final, A_expected, D3, G3, B3);
			
			// Restart Gradients
			
			G1.setZero();
			G2.setZero();
			
			GU1.setZero();
			GU2.setZero();
			
			B1.setZero();
			B2.setZero();
			
			// Empty D Matrix
			
			D1_future.setZero();
			D2_future.setZero();
			
			D_output_t.setZero();
			
			// Back Propagation Through Time
			
			for (int t = time_steps - 1; t > -1; --t){
			
				// Define Pixels to Evaluate
				
				auto X_t = samples_batch.middleCols(t * input, input);
				
				// Define H buffers
				
				auto H1_past = H1_buffer[t].topRows(current_batch_size);
				auto H2_past = H2_buffer[t].topRows(current_batch_size);
				
				auto H1_current = H1_buffer[t+1].topRows(current_batch_size);
				auto H2_current = H2_buffer[t+1].topRows(current_batch_size);
				
				if (t == time_steps - 1){
					
					D_output_t = D3;
				}
				else{
				
					D_output_t.setZero();
				}
				
				// Layer 2 - Layer 1
				
				propagation::back_tanh_rnn(W3, U2, D_output_t, D2_future, H2_current, H1_current, H2_past, D2_current, G2, GU2, B2);
				
				// Layer 1 - Input
				
				propagation::back_tanh_rnn(W2, U1, D2_current, D1_future, H1_current, X_t, H1_past, D1_current, G1, GU1, B1);
				
				// Update Future
				
				D2_future = D2_current;
				D1_future = D1_current;	
			}
		
			// Update Weights and bias
			
			W1 -= learning_rate * G1;
			W2 -= learning_rate * G2;
			W3 -= learning_rate * G3;
			
			U1 -= learning_rate * GU1;
			U2 -= learning_rate * GU2;
			
			b1 -= learning_rate * B1;
			b2 -= learning_rate * B2;
			b3 -= learning_rate * B3;
			
			
			
			
		}
	
	costs.push_back(cost / number_samples);
	
	std::cout << "Epoch: " << epoch + 1 << std::endl;
	std::cout << "Cost: " << cost / number_samples << std::endl;
	}
	
	// Test Phase
	
	float test_phase = 0.84f;
	int points_to_generate = 500;

	Eigen::VectorXf generated(time_steps + points_to_generate);
	Eigen::VectorXf expected(time_steps + points_to_generate);
	
	// First known dots
    	
    	for (int t = 0; t < (time_steps + points_to_generate); t++){
    		
    		float x = static_cast<float>(t) * dx;
    		expected(t) = std::sin(x + test_phase);
    	}
    	
    	for (int t = 0; t < time_steps; t++) {
    		
    		generated(t) = expected(t);	
    	}
	
	Eigen::MatrixXf A3(1, output);
	Eigen::MatrixXf X_t(1, input);
			
	std::vector<Eigen::MatrixXf> H1t_buffer;
	std::vector<Eigen::MatrixXf> H2t_buffer;

	H1t_buffer.reserve(time_steps + 1);
	H2t_buffer.reserve(time_steps + 1);

	for (int t = 0; t < time_steps + 1; ++t){
	
		H1t_buffer.emplace_back(1, layer_1);
  		H2t_buffer.emplace_back(1, layer_2);
	}	
	
	int indice_gen = time_steps - 1;
	
	for (int i = 0; i < points_to_generate; i++){
		
		int start = indice_gen - time_steps + 1;
		
		Eigen::VectorXf sample_generated = generated.segment(start, time_steps);
		
		H1t_buffer[0].setZero();
		H2t_buffer[0].setZero();
			
		// Forward Propagation
			
		for (int t = 0; t < time_steps; t++){
			
			// Define Pixels to Evaluate
			
			X_t(0, 0) = sample_generated(t);
			
			// Define H buffers
				
			auto& H1_past = H1t_buffer[t];
			auto& H2_past = H2t_buffer[t];
				
			auto& H1_current = H1t_buffer[t+1];
			auto& H2_current = H2t_buffer[t+1];
				
			// Input - Layer 1
				
			propagation::forward_tanh_rnn(W1, U1, b1, X_t, H1_past, H1_current);
				
			// Input - Layer 2
				
			propagation::forward_tanh_rnn(W2, U2, b2, H1_current, H2_past, H2_current);
		}
			
		auto& H2_final = H2t_buffer[time_steps];
			
		// Layer 2 - Layer 3
			
		propagation::forward_lineal(W3, b3, H2_final, A3);
		
		indice_gen++;
		
		generated(indice_gen) = A3(0, 0);
		
		std::cout << "Expected: " << expected(indice_gen) << std::endl;
		std::cout << "Prediction: " << A3(0, 0) << std::endl;
	}
	
	std::ofstream file("results.csv");
	
	file << "x,expected,generated\n";
	
	for (Eigen::Index i = 0; i < generated.size(); i++){
	
		float x = static_cast<float>(i) * dx;
		
		file << x << "," << expected(i) << "," << generated(i) << "\n";
	}
	
	file.close();

	
	
	
	
	
	
	
	
	
	
	
	
	
	

	return 0;
}
