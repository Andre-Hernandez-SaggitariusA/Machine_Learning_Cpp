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
constexpr int output = 1;

// Define Number of Epochs
	
constexpr int epochs = 500;
	
// Define Batch Size
	
constexpr int batch_size = 1024;
	
// Define Learning Parameters
	
constexpr float learning_rate_base = 0.001f;
constexpr float learning_rate = learning_rate_base;

// Define Weights and Bias
	
inline Eigen::MatrixXf W1, W2, W3;
inline Eigen::MatrixXf U1, U2;
inline Eigen::MatrixXf b1, b2, b3;
inline Eigen::MatrixXf unused_1, unused_2;

void parallel_parameters(){

	// Define Number of Threads for Paralelization
	
	const int num_threads = omp_get_num_procs();
	
	omp_set_dynamic(0);
	
	omp_set_num_threads(num_threads);
	Eigen::setNbThreads(4);
}

void create_dataset(Eigen::Ref<Eigen::MatrixXf> samples,
		    Eigen::Ref<Eigen::MatrixXf> answers){
	
	#pragma omp parallel
	{
	
		const int tid = omp_get_thread_num();
		
		// Initialize Random Generator
		
		std::mt19937 data_generator(123u + tid);
		
		std::uniform_real_distribution<float> phase_distance(0.0f, 2.0f * pi);
		std::uniform_real_distribution<float> noise(-0.005f, 0.005f);
		std::uniform_real_distribution<float> multy_value(0.0f, 1.0f);
		std::uniform_real_distribution<float> multx_value(0.0f, 1.0f);
		
		#pragma omp for
		for (Eigen::Index i = 0; i < number_samples; i++){
		
			float phase = phase_distance(data_generator);
			float multx = multx_value(data_generator);
			
			for (Eigen::Index t = 0; t < time_steps; t++){
			
				float x = t * dx;
				samples(i, t) = std::sin(x + phase) + noise(data_generator);
			}
			
			float xf = time_steps * dx;
			answers(i, 0) = std::sin(xf + phase);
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
	Eigen::MatrixXf answers(number_samples, 1);
	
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
		W3 = load_values(archive, layer_2, output);
		std::getline(archive, line);
		
		std::getline(archive, line);
		U1 = load_values(archive, layer_1, layer_1);
		std::getline(archive, line);
		
		std::getline(archive, line);
		U2 = load_values(archive, layer_2, layer_2);
		std::getline(archive, line);
		
		std::getline(archive, line);
		b1 = load_values(archive, 1, layer_1);
		std::getline(archive, line);
		
		std::getline(archive, line);
		b2 = load_values(archive, 1, layer_2);
		std::getline(archive, line);
		
		std::getline(archive, line);
		b3 = load_values(archive, 1, output);		
	}
	else{
	
		std::tie(W1, b1) = init::init_xavier(input, layer_1);
		std::tie(U1, unused_1) = init::init_xavier(layer_1, layer_1);
		std::tie(W2, b2) = init::init_xavier(layer_1, layer_2);
		std::tie(U2, unused_2) = init::init_xavier(layer_2, layer_2);
		std::tie(W3, b3) = init::init_xavier(layer_2, output);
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
	
	// Define Chrono
	
	double total_forward_ms = 0.0;
	double total_backward_ms = 0.0;
	
	// Start Training
	
	for (int epoch = 0; epoch < epochs; epoch++){
	
		double cost = 0.0;
		
		std::shuffle(indices.begin(), indices.end(), shuffle_generator);
	
		for (int indice = 0; indice < number_samples; indice += batch_size){
		
			int current_batch_size = std::min(batch_size, number_samples - indice);
			
			// Define current batch size for buffers
			
			auto samples_batch = samples_batch_buffer.topRows(current_batch_size);
			auto A_expected = A_expected_buffer.topRows(current_batch_size);
			
			auto A3 = A3_buffer.topRows(current_batch_size);
			auto D3 = D3_buffer.topRows(current_batch_size);
		
			Eigen::MatrixXf* D1_future_ptr = &D1_future_buffer;
			Eigen::MatrixXf* D2_future_ptr = &D2_future_buffer;
			
			Eigen::MatrixXf* D1_current_ptr = &D1_current_buffer;
			Eigen::MatrixXf* D2_current_ptr = &D2_current_buffer;
			
			auto D_output_t = D_output_t_buffer.topRows(current_batch_size);
			
			#pragma omp parallel for
			for (int i = 0; i < current_batch_size; i++){
			
				samples_batch.row(i) = samples.row(indices[indice + i]);
				A_expected(i, 0) = answers(indices[indice + i], 0);
			}
			
			H1_buffer[0].topRows(current_batch_size).setZero();
			H2_buffer[0].topRows(current_batch_size).setZero();
			
			// Forward Propagation
			
			auto start_forward = std::chrono::high_resolution_clock::now();
			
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
			
			auto end_forward = std::chrono::high_resolution_clock::now();
			
			total_forward_ms += std::chrono::duration<double, std::milli>(end_forward - start_forward).count();
			
			// Loss Calculation
			
			double batch_loss = (A3 - A_expected).squaredNorm();
			cost += batch_loss;
			
			// Back Propagation
			
			// Layer 3 - Layer 2
			
			auto start_backward = std::chrono::high_resolution_clock::now();
			
			propagation::back_lineal(A3, H2_final, A_expected, D3, G3, B3);
			
			// Restart Gradients
			
			G1.setZero();
			G2.setZero();
			
			GU1.setZero();
			GU2.setZero();
			
			B1.setZero();
			B2.setZero();
			
			// Empty D Matrix
			
			D1_future_ptr->topRows(current_batch_size).setZero();
			D2_future_ptr->topRows(current_batch_size).setZero();
			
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
				
				// Define D buffers
				
				auto D1_future = D1_future_ptr->topRows(current_batch_size);
				auto D2_future = D2_future_ptr->topRows(current_batch_size);
				
				auto D1_current = D1_current_ptr->topRows(current_batch_size);
				auto D2_current = D2_current_ptr->topRows(current_batch_size);
				
				if (t == time_steps - 1){
					
					D_output_t = D3;
				}
				
				if (t == time_steps - 2){
				
					D_output_t.setZero();
				}
				
				// Layer 2 - Layer 1
				
				propagation::back_tanh_rnn(W3, U2, D_output_t, D2_future, H2_current, H1_current, H2_past, D2_current, G2, GU2, B2);
				
				// Layer 1 - Input
				
				propagation::back_tanh_rnn(W2, U1, D2_current, D1_future, H1_current, X_t, H1_past, D1_current, G1, GU1, B1);
				
				// Update Future
				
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
			
			U1 -= learning_rate * GU1 * inv_batch_size;
			U2 -= learning_rate * GU2 * inv_batch_size;
			
			b1 -= learning_rate * B1 * inv_batch_size;
			b2 -= learning_rate * B2 * inv_batch_size;
			b3 -= learning_rate * B3 * inv_batch_size;			
		}
	
	costs.push_back(cost / number_samples);
	
	std::cout << "Epoch: " << epoch + 1 << std::endl;
	std::cout << "Cost: " << cost / number_samples << std::endl;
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
	save_values(archive, "U1", U1);
	save_values(archive, "U2", U2);
	save_values(archive, "b1", b1);
	save_values(archive, "b2", b2);
	save_values(archive, "b3", b3);
}

void testing(){

	// Test Phase
	
	float test_phase = 0.53f;
	int points_to_generate = 1000;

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
	
	for (int i = 0; i < 1; i++){
	
		training();
	}
	
	auto end = std::chrono::high_resolution_clock::now();
			
	float total = std::chrono::duration<double, std::milli>(end - start).count();
	
	std::cout << "Training Time: " << total << std::endl;
	
	testing();
	
	return 0;
}
