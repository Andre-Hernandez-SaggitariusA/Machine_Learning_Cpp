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
#include <sstream>
#include <string>
#include <filesystem>

// Define Global Parameters

// Define Pi value

constexpr float pi = 3.14159265358979323846f;

// Define Dataset Parameters

constexpr int time_steps = 50;
constexpr int number_samples = 50000;
constexpr float dx = 0.05f;

// Define Number of Neurons per Layer

constexpr int input = 1;
constexpr int layer_1 = 32;
constexpr int layer_2 = 16;
constexpr int layer_3 = 8;
constexpr int output = 1;

constexpr int rollout = 10;

// Define Number of Epochs
	
constexpr int epochs = 100;

// Define Batch Size
	
constexpr int batch_size = 256;
	
// Define Learning Parameters
	
constexpr float learning_rate_base = 0.001f;
constexpr float learning_rate = learning_rate_base;

// Define Weights and Bias
	
inline Eigen::MatrixXf W1, W2, W3, W4;
inline Eigen::MatrixXf U1, U2, U3;
inline Eigen::MatrixXf b1, b2, b3, b4;
inline Eigen::MatrixXf unused_1, unused_2, unused_3;

void parallel_parameters(){

	// Define Number of Threads for Paralelization
	
	const int num_threads = omp_get_num_procs();
	
	omp_set_dynamic(0);
	
	omp_set_num_threads(num_threads);
	Eigen::setNbThreads(1);
}

std::tuple<float, float, float> random_generator(std::mt19937& generator){
	
	std::uniform_real_distribution<float> phase(0.0f, 2.0f * pi);
	std::uniform_real_distribution<float> mult(0.0f, 1.0f);
	
	float phase_value = phase(generator);
	float ampli_value = mult(generator);
	float frecu_value = mult(generator);
	
	return {phase_value, ampli_value, frecu_value};
}

float senoid_value(float x, float p, float a, float w){

	float value = a * std::sin(w * x + p);
	
	return value;
}

void create_dataset(Eigen::Ref<Eigen::MatrixXf> samples,
		    Eigen::Ref<Eigen::MatrixXf> answers){
	
	#pragma omp parallel
	{
	
		const int tid = omp_get_thread_num();
		
		// Initialize Random Generator
		
		std::mt19937 data_generator(123u + tid);
		
		std::uniform_real_distribution<float> noise(-0.0000f, 0.0000f);
		
		#pragma omp for
		for (Eigen::Index i = 0; i < number_samples; i++){
			
			auto [p1, a1, w1] = random_generator(data_generator);
			auto [p2, a2, w2] = random_generator(data_generator);
			auto [p3, a3, w3] = random_generator(data_generator);
			
			for (Eigen::Index t = 0; t < time_steps; t++){
				
				float x = t * dx;
				samples(i, t) = senoid_value(x, p1, a1, w1) + noise(data_generator);
				samples(i, t) += senoid_value(x, p2, a2, w2) + noise(data_generator);
				samples(i, t) += senoid_value(x, p3, a3, w3) + noise(data_generator);
			}
			
			for (Eigen::Index t = 0; t < rollout; t++){
				
				float xf = static_cast<float>(time_steps + t) * dx;
				answers(i, t) = senoid_value(xf, p1, a1, w1) ;
				answers(i, t) += senoid_value(xf, p2, a2, w2);
				answers(i, t) += senoid_value(xf, p3, a3, w3);
			}
		}
	}	    
}

void save_values(std::ofstream& archive, const std::string& Name, Eigen::Ref<const Eigen::MatrixXf> Matrix){
	
	archive << Name << "\n";
		
	for (Eigen::Index j = 0; j < Matrix.rows(); j++){
		for (Eigen::Index i = 0; i < Matrix.cols(); i++){
		
			archive << Matrix(j, i);
			
			if (i < Matrix.cols() - 1){
				
				archive << ',';
			}
		}
		
		archive << "\n";
	}
	archive << "\n";
}	

Eigen::MatrixXf load_values(std::ifstream& archive, int rows, int cols){
	
	Eigen::MatrixXf Matrix(rows, cols);
	
	std::string line;
	
	for (int j = 0; j < rows; j++){
	
		std::getline(archive, line);
		
		std::stringstream ss(line);
		std::string value;
		
		for (int i = 0; i < cols; i++){
			
			std::getline(ss, value, ',');
			
			Matrix(j, i) = std::stof(value);
		}
	}

	return Matrix;
}

void training(){

	// Define Number of Threads for Paralelization
	
	parallel_parameters();
	
	// Define Shuffle Random Generator
	
	std::mt19937 shuffle_generator(123);
	
	// Create DataSet
	
	Eigen::MatrixXf samples(number_samples, time_steps);
	Eigen::MatrixXf answers(number_samples, rollout);
	
	create_dataset(samples, answers);
	
	// Initialize Weights and bias
	
	if (std::filesystem::exists("values.csv")){
		
		std::ifstream archive("values.csv");
		
		std::string line;
		
		std::getline(archive, line);
		W1 = load_values(archive, input, layer_1);
		std::getline(archive, line);
		
		std::getline(archive, line);
		W2 = load_values(archive, layer_1, layer_2);
		std::getline(archive, line);
		
		std::getline(archive, line);
		W3 = load_values(archive, layer_2, layer_3);
		std::getline(archive, line);
		
		std::getline(archive, line);
		W4 = load_values(archive, layer_3, output);
		std::getline(archive, line);
		
		std::getline(archive, line);
		U1 = load_values(archive, layer_1, layer_1);
		std::getline(archive, line);
		
		std::getline(archive, line);
		U2 = load_values(archive, layer_2, layer_2);
		std::getline(archive, line);
		
		std::getline(archive, line);
		U3 = load_values(archive, layer_3, layer_3);
		std::getline(archive, line);
		
		std::getline(archive, line);
		b1 = load_values(archive, 1, layer_1);
		std::getline(archive, line);
		
		std::getline(archive, line);
		b2 = load_values(archive, 1, layer_2);
		std::getline(archive, line);
		
		std::getline(archive, line);
		b3 = load_values(archive, 1, layer_3);
		std::getline(archive, line);
		
		std::getline(archive, line);
		b4 = load_values(archive, 1, output);		
	}
	else{
	
		std::tie(W1, b1) = init::init_xavier(input, layer_1);
		std::tie(U1, unused_1) = init::init_xavier(layer_1, layer_1);
		std::tie(W2, b2) = init::init_xavier(layer_1, layer_2);
		std::tie(U2, unused_2) = init::init_xavier(layer_2, layer_2);
		std::tie(W3, b3) = init::init_xavier(layer_2, layer_3);
		std::tie(U3, unused_3) = init::init_xavier(layer_3, layer_3);
		std::tie(W4, b4) = init::init_xavier(layer_3, output);
	}
	
	// Define Data Empty Lists
	
	std::vector<double> costs;
	
	// Initialize Indices Vector
	
	std::vector<int> indices(number_samples);
	std::iota(indices.begin(), indices.end(), 0);
	
	// Initialize Buffers
	
	Eigen::MatrixXf samples_batch_buffer(batch_size, input*time_steps);
	Eigen::MatrixXf A_expected_buffer(batch_size, output);
	
	// Initialize Calculation Buffers

	Eigen::MatrixXf A4_buffer(batch_size, output);
	Eigen::MatrixXf D4_buffer(batch_size, output);

	Eigen::MatrixXf G1(input, layer_1);
	Eigen::MatrixXf G2(layer_1, layer_2);
	Eigen::MatrixXf G3(layer_2, layer_3);
	Eigen::MatrixXf G4(layer_3, output);
	
	Eigen::MatrixXf GU1(layer_1, layer_1);
	Eigen::MatrixXf GU2(layer_2, layer_2);
	Eigen::MatrixXf GU3(layer_3, layer_3);
	
	Eigen::MatrixXf B1(1, layer_1);
	Eigen::MatrixXf B2(1, layer_2);
	Eigen::MatrixXf B3(1, layer_3);
	Eigen::MatrixXf B4(1, output);
	
	Eigen::MatrixXf D1_future_buffer(batch_size, layer_1);
	Eigen::MatrixXf D2_future_buffer(batch_size, layer_2);
	Eigen::MatrixXf D3_future_buffer(batch_size, layer_3);
	
	Eigen::MatrixXf D1_current_buffer(batch_size, layer_1);
	Eigen::MatrixXf D2_current_buffer(batch_size, layer_2);
	Eigen::MatrixXf D3_current_buffer(batch_size, layer_3);
	
	Eigen::MatrixXf D_output_t_buffer(batch_size, output);
	
	std::vector<Eigen::MatrixXf> H1_buffer;
	std::vector<Eigen::MatrixXf> H2_buffer;
	std::vector<Eigen::MatrixXf> H3_buffer;

	H1_buffer.reserve(time_steps + 1);
	H2_buffer.reserve(time_steps + 1);
	H3_buffer.reserve(time_steps + 1);

	for (int t = 0; t <= time_steps; ++t){
	
		H1_buffer.emplace_back(batch_size, layer_1);
    		H2_buffer.emplace_back(batch_size, layer_2);
    		H3_buffer.emplace_back(batch_size, layer_3);
	}
	
	// Define Chrono
	
	double total_forward_ms = 0.0;
	double total_backward_ms = 0.0;
	
	// Start Training
	
	for (int epoch = 0; epoch < epochs; epoch++){
		
		auto start_epoch = std::chrono::high_resolution_clock::now();
		
		double cost = 0.0;
		
		std::shuffle(indices.begin(), indices.end(), shuffle_generator);
	
		for (int indice = 0; indice < number_samples; indice += batch_size){
		
			int current_batch_size = std::min(batch_size, number_samples - indice);
			
			// Define current batch size for buffers
			
			Eigen::MatrixXf samples_batch = samples_batch_buffer.topRows(current_batch_size);
			auto A_expected = A_expected_buffer.topRows(current_batch_size);
			
			auto A4 = A4_buffer.topRows(current_batch_size);
			auto D4 = D4_buffer.topRows(current_batch_size);
		
			Eigen::MatrixXf* D1_future_ptr = &D1_future_buffer;
			Eigen::MatrixXf* D2_future_ptr = &D2_future_buffer;
			Eigen::MatrixXf* D3_future_ptr = &D3_future_buffer;
			
			Eigen::MatrixXf* D1_current_ptr = &D1_current_buffer;
			Eigen::MatrixXf* D2_current_ptr = &D2_current_buffer;
			Eigen::MatrixXf* D3_current_ptr = &D3_current_buffer;
			
			auto D_output_t = D_output_t_buffer.topRows(current_batch_size);
			
			#pragma omp parallel for
			for (int i = 0; i < current_batch_size; i++){
			
				samples_batch.row(i) = samples.row(indices[indice + i]);
			}
			
			for (int roll = 0; roll < rollout; roll++){
			
			#pragma omp parallel for
			for (int i = 0; i < current_batch_size; i++){
			
				A_expected(i, 0) = answers(indices[indice + i], roll);
			}
			
			H1_buffer[0].topRows(current_batch_size).setZero();
			H2_buffer[0].topRows(current_batch_size).setZero();
			H3_buffer[0].topRows(current_batch_size).setZero();
			
			// Forward Propagation
			
			auto start_forward = std::chrono::high_resolution_clock::now();
			
			for (int t = 0; t < time_steps; t++){
			
				// Define Pixels to Evaluate
				
				auto X_t = samples_batch.middleCols((t + roll) * input, input);
				
				// Define H buffers
				
				auto H1_past = H1_buffer[t].topRows(current_batch_size);
				auto H2_past = H2_buffer[t].topRows(current_batch_size);
				auto H3_past = H3_buffer[t].topRows(current_batch_size);
				
				auto H1_current = H1_buffer[t+1].topRows(current_batch_size);
				auto H2_current = H2_buffer[t+1].topRows(current_batch_size);
				auto H3_current = H3_buffer[t+1].topRows(current_batch_size);
				
				// Input - Layer 1
				
				propagation::forward_tanh_rnn(W1, U1, b1, X_t, H1_past, H1_current);
				
				// Layer 1 - Layer 2
				
				propagation::forward_tanh_rnn(W2, U2, b2, H1_current, H2_past, H2_current);
				
				// Layer 2 - Layer 3
				
				propagation::forward_tanh_rnn(W3, U3, b3, H2_current, H3_past, H3_current);
			}
			
			auto H3_final = H3_buffer[time_steps].topRows(current_batch_size);
			
			// Layer 3 - Layer 4
			
			propagation::forward_lineal(W4, b4, H3_final, A4);
			
			auto end_forward = std::chrono::high_resolution_clock::now();
			
			total_forward_ms += std::chrono::duration<double, std::milli>(end_forward - start_forward).count();
			
			// Loss Calculation
			
			double batch_loss = (A4 - A_expected).squaredNorm();
			cost += batch_loss;
			
			// Back Propagation
			
			auto start_backward = std::chrono::high_resolution_clock::now();
			
			// Layer 4 - Layer 3
			
			propagation::back_lineal(A4, H3_final, A_expected, D4, G4, B4);
			
			// Restart Gradients
			
			G1.setZero();
			G2.setZero();
			G3.setZero();
			
			GU1.setZero();
			GU2.setZero();
			GU3.setZero();
			
			B1.setZero();
			B2.setZero();
			B3.setZero();
			
			// Empty D Matrix
			
			D1_future_ptr->topRows(current_batch_size).setZero();
			D2_future_ptr->topRows(current_batch_size).setZero();
			D3_future_ptr->topRows(current_batch_size).setZero();
			
			D_output_t.setZero();
			
			// Back Propagation Through Time
			
			for (int t = time_steps - 1; t > -1; --t){
			
				// Define Pixels to Evaluate
				
				auto X_t = samples_batch.middleCols((t + roll) * input, input);
				
				// Define H buffers
				
				auto H1_past = H1_buffer[t].topRows(current_batch_size);
				auto H2_past = H2_buffer[t].topRows(current_batch_size);
				auto H3_past = H3_buffer[t].topRows(current_batch_size);
				
				auto H1_current = H1_buffer[t+1].topRows(current_batch_size);
				auto H2_current = H2_buffer[t+1].topRows(current_batch_size);
				auto H3_current = H3_buffer[t+1].topRows(current_batch_size);
				
				// Define D buffers
				
				auto D1_future = D1_future_ptr->topRows(current_batch_size);
				auto D2_future = D2_future_ptr->topRows(current_batch_size);
				auto D3_future = D3_future_ptr->topRows(current_batch_size);
				
				auto D1_current = D1_current_ptr->topRows(current_batch_size);
				auto D2_current = D2_current_ptr->topRows(current_batch_size);
				auto D3_current = D3_current_ptr->topRows(current_batch_size);
				
				if (t == time_steps - 1){
					
					D_output_t = D4;
				}
				
				if (t == time_steps - 2){
				
					D_output_t.setZero();
				}
				
				// Layer 3 - Layer 2
				
				propagation::back_tanh_rnn(W4, U3, D_output_t, D3_future, H3_current, H2_current, H3_past, D3_current, G3, GU3, B3);
				
				// Layer 1 - Input
				
				propagation::back_tanh_rnn(W3, U2, D3_current, D2_future, H2_current, H1_current, H2_past, D2_current, G2, GU2, B2);
				
				// Layer 1 - Input
				
				propagation::back_tanh_rnn(W2, U1, D2_current, D1_future, H1_current, X_t, H1_past, D1_current, G1, GU1, B1);
				
				// Update Future
				
				std::swap(D3_future_ptr, D3_current_ptr);
				std::swap(D2_future_ptr, D2_current_ptr);
				std::swap(D1_future_ptr, D1_current_ptr);	
			}
		
			auto end_backward = std::chrono::high_resolution_clock::now();
			
			total_backward_ms += std::chrono::duration<double, std::milli>(end_backward - start_backward).count();
			
			// Update Weights and bias
			
			const float inv_batch_size = 1.0f / static_cast<float>(current_batch_size);
			
			W1 -= learning_rate * G1 * inv_batch_size;
			W2 -= learning_rate * G2 * inv_batch_size;
			W3 -= learning_rate * G3 * inv_batch_size;
			W4 -= learning_rate * G4 * inv_batch_size;
			
			U1 -= learning_rate * GU1 * inv_batch_size;
			U2 -= learning_rate * GU2 * inv_batch_size;
			U3 -= learning_rate * GU3 * inv_batch_size;
			
			b1 -= learning_rate * B1 * inv_batch_size;
			b2 -= learning_rate * B2 * inv_batch_size;
			b3 -= learning_rate * B3 * inv_batch_size;
			b4 -= learning_rate * B4 * inv_batch_size;
			
			samples_batch.conservativeResize(Eigen::NoChange, samples_batch.cols() + 1);
			samples_batch.col(samples_batch.cols() - 1) << A4;
			
			auto end_epoch = std::chrono::high_resolution_clock::now();
			
			double total_epoch_ms = std::chrono::duration<double, std::milli>(end_epoch - start_epoch).count();
			
			}
		}
	
		auto end_epoch = std::chrono::high_resolution_clock::now();
			
		double total_epoch_ms = std::chrono::duration<double, std::milli>(end_epoch - start_epoch).count();
	
		costs.push_back(cost / number_samples);
	
		std::cout << "Epoch: " << epoch + 1 << std::endl;
		std::cout << "Cost: " << cost / number_samples << std::endl;
		std::cout << "Time: " << total_epoch_ms << std::endl;
	}
	
	std::cout << "Forward Time: " << total_forward_ms << std::endl;
	std::cout << "Backward Time: " << total_backward_ms << std::endl;
	
	// Save Values
	
	std::ofstream archive("values.csv");
	
	if (!archive.is_open()){
	
		std::cout << "Error" << std::endl;
	}
	
	save_values(archive, "W1", W1);
	save_values(archive, "W2", W2);
	save_values(archive, "W3", W3);
	save_values(archive, "W4", W4);
	save_values(archive, "U1", U1);
	save_values(archive, "U2", U2);
	save_values(archive, "U3", U3);
	save_values(archive, "b1", b1);
	save_values(archive, "b2", b2);
	save_values(archive, "b3", b3);
	save_values(archive, "b4", b4);
}

void testing(){

	// Test Phase
	
	float test_phase1 = 0.53f;
	float test_phase2 = 0.67f;
	float test_phase3 = pi;
	float test_w1 = 0.60f;
	float test_w2 = 0.57f;
	float test_w3 = 0.89f;
	float test_a1 = 0.76f;
	float test_a2 = 0.23f;
	float test_a3 = 0.78f;
	float multx = 0.3f;
	float multy = 0.24f;
	int points_to_generate = 1000;

	Eigen::VectorXf generated(time_steps + points_to_generate);
	Eigen::VectorXf expected(time_steps + points_to_generate);
	
	// Initialize Weights and bias
	
	if (std::filesystem::exists("values.csv")){
		
		std::ifstream archive("values.csv");
		
		std::string line;
		
		std::getline(archive, line);
		W1 = load_values(archive, input, layer_1);
		std::getline(archive, line);
		
		std::getline(archive, line);
		W2 = load_values(archive, layer_1, layer_2);
		std::getline(archive, line);
		
		std::getline(archive, line);
		W3 = load_values(archive, layer_2, layer_3);
		std::getline(archive, line);
		
		std::getline(archive, line);
		W4 = load_values(archive, layer_3, output);
		std::getline(archive, line);
		
		std::getline(archive, line);
		U1 = load_values(archive, layer_1, layer_1);
		std::getline(archive, line);
		
		std::getline(archive, line);
		U2 = load_values(archive, layer_2, layer_2);
		std::getline(archive, line);
		
		std::getline(archive, line);
		U3 = load_values(archive, layer_3, layer_3);
		std::getline(archive, line);
		
		std::getline(archive, line);
		b1 = load_values(archive, 1, layer_1);
		std::getline(archive, line);
		
		std::getline(archive, line);
		b2 = load_values(archive, 1, layer_2);
		std::getline(archive, line);
		
		std::getline(archive, line);
		b3 = load_values(archive, 1, layer_3);
		std::getline(archive, line);
		
		std::getline(archive, line);
		b4 = load_values(archive, 1, output);		
	}
	else{
	
		std::tie(W1, b1) = init::init_xavier(input, layer_1);
		std::tie(U1, unused_1) = init::init_xavier(layer_1, layer_1);
		std::tie(W2, b2) = init::init_xavier(layer_1, layer_2);
		std::tie(U2, unused_2) = init::init_xavier(layer_2, layer_2);
		std::tie(W3, b3) = init::init_xavier(layer_2, layer_3);
		std::tie(U3, unused_3) = init::init_xavier(layer_3, layer_3);
		std::tie(W4, b4) = init::init_xavier(layer_3, output);
	}
	
	// First known dots
    	
    	for (int t = 0; t < (time_steps + points_to_generate); t++){
    		
    		float x = static_cast<float>(t) * dx;
    		expected(t) = test_a1 * std::sin(test_w1 * x + test_phase1);
    		expected(t) += test_a2 * std::sin(test_w2 * x + test_phase2);
    		expected(t) += test_a3 * std::sin(test_w3 * x + test_phase3);
    	}
    	
    	for (int t = 0; t < time_steps; t++) {
    		
    		generated(t) = expected(t);	
    	}
	
	Eigen::MatrixXf A4(1, output);
	Eigen::MatrixXf X_t(1, input);
			
	std::vector<Eigen::MatrixXf> H1t_buffer;
	std::vector<Eigen::MatrixXf> H2t_buffer;
	std::vector<Eigen::MatrixXf> H3t_buffer;

	H1t_buffer.reserve(time_steps + 1);
	H2t_buffer.reserve(time_steps + 1);
	H3t_buffer.reserve(time_steps + 1);

	for (int t = 0; t < time_steps + 1; ++t){
	
		H1t_buffer.emplace_back(1, layer_1);
  		H2t_buffer.emplace_back(1, layer_2);
  		H3t_buffer.emplace_back(1, layer_3);
	}	
	
	int indice_gen = time_steps - 1;
	int generated_points = 0;
	
	while (generated_points < points_to_generate){
		
		int start = indice_gen - time_steps + 1;
		
		Eigen::VectorXf sample_generated = generated.segment(start, time_steps);
		
		H1t_buffer[0].setZero();
		H2t_buffer[0].setZero();
		H3t_buffer[0].setZero();
			
		// Forward Propagation
			
		for (int t = 0; t < time_steps; t++){
			
			// Define Pixels to Evaluate
			
			X_t(0, 0) = sample_generated(t);
			
			// Define H buffers
				
			auto& H1_past = H1t_buffer[t];
			auto& H2_past = H2t_buffer[t];
			auto& H3_past = H3t_buffer[t];
				
			auto& H1_current = H1t_buffer[t+1];
			auto& H2_current = H2t_buffer[t+1];
			auto& H3_current = H3t_buffer[t+1];
				
			// Input - Layer 1
				
			propagation::forward_tanh_rnn(W1, U1, b1, X_t, H1_past, H1_current);
				
			// Layer 1 - Layer 2
				
			propagation::forward_tanh_rnn(W2, U2, b2, H1_current, H2_past, H2_current);
			
			// Layer 2 - Layer 3
				
			propagation::forward_tanh_rnn(W3, U3, b3, H2_current, H3_past, H3_current);
		}
			
		auto& H3_final = H3t_buffer[time_steps];
			
		// Layer 3 - Layer 4
			
		propagation::forward_lineal(W4, b4, H3_final, A4);
		
		int current_output = std::min(output, points_to_generate - generated_points);
		
		generated(indice_gen + 1) = A4(0, 0);
		
		indice_gen += 1;
		generated_points += 1;
	}
	
	std::ofstream file("results.csv");
	
	file << "x,expected,generated\n";
	
	for (Eigen::Index i = 0; i < generated.size(); i++){
	
		float x = static_cast<float>(i) * dx;
		
		file << x << "," << expected(i) << "," << generated(i) << "\n";
	}
	
	file.close();
}

int main(){
	
	auto start = std::chrono::high_resolution_clock::now();
	
	training();
	
	auto end = std::chrono::high_resolution_clock::now();
			
	float total = std::chrono::duration<double, std::milli>(end - start).count();
	
	std::cout << "Training Time: " << total << std::endl;
	
	testing();
	
	return 0;
}
