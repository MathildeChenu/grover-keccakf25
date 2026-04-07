# Author: Mathilde Chenu 
# Date: March 2026
# Implementation of Keccak-F(25) 
# Uses a working register of 25 qubits to keep the internal 
# state. Computatiosn are performed in-place.
# The Grover part works for input up to 23 qubits. 

import math
import numpy as np
import matplotlib.pyplot as plt
import itertools

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import SparsePauliOp, Operator
from qiskit.transpiler import generate_preset_pass_manager
from qiskit.circuit.library import XGate, AndGate, ZGate, MCMTGate, grover_operator

from qiskit_aer import AerSimulator

from qiskit_ibm_runtime import QiskitRuntimeService
from qiskit_ibm_runtime import SamplerV2 as Sampler

from keccak_quantum import *

# Tests
def test_parity():
	print("Test parity: ")
	circuit = QuantumCircuit(26)
	l = [0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1]
	for i in range(25):
		if l[i] == 1:
			circuit.x(i)
	parity(circuit, 1, 25)
	circuit.measure_all()
	#print(circuit.decompose())
	run_circuit_statevector(circuit)
	print("  11011100000011000001001110 is the expected value")

def test_add_parity():
	print("Test add_parity: ")
	circuit = QuantumCircuit(25)
	l = [0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1]
	for i in range(25):
		if l[i] == 1:
			circuit.x(i)
	column_index = 1
	add_parity(circuit, column_index, column_index-1)
	add_parity(circuit, column_index, column_index+1)
	circuit.measure_all()
	#print(circuit.decompose())
	run_circuit_statevector(circuit)
	print("  1001000101010010011101011 is the expected value for column 1")

def test_theta():
	print("Test theta: ")
	circuit = QuantumCircuit(25)
	# test value
	l = [0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1]
	for i in range(25):
		if l[i] == 1:
			circuit.x(i)
	theta(circuit)
	circuit.measure_all()
	#print(circuit.decompose())
	#print("circuit depth:")
	#print(circuit.decompose().depth())
	#print(circuit.decompose().count_ops())
	run_circuit_statevector(circuit)
	print("  0001110100110001011011010 is the expected value (little endian)")

def test_reverse_theta():
	print("Test reverse_theta: ")
	circuit = QuantumCircuit(25)
	# test value
	l = [0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1]
	for i in range(25):
		if l[i] == 1:
			circuit.x(i)
	theta(circuit)
	reverse_theta(circuit)
	circuit.measure_all()
	#print(circuit.decompose())
	#print("circuit depth:")
	#print(circuit.decompose().depth())
	#print(circuit.decompose().count_ops())
	run_circuit_statevector(circuit)
	print("  1011100000011000001001110 is the expected value")

def test_pi():
	# TESTING PI
	# Testing value to check that the permutation is operating correctly
	# Value at index:
	# [0, 1,  2,  3,  4, 5,  6,  7, 8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
	# should receive the value at index:
	# [0, 15, 5, 20, 10, 6, 21, 11, 1, 16, 12,  2, 17,  7, 22, 18,  8, 23, 13,  3, 24, 14,  4, 19,  9]
	# (that is, qubit at position 1 gets the value of the qubit in position 15
	# 			qubit at position 2 gets the value of the qubit in position 5, 
	#			...)
	print("Test pi: ")
	circuit = QuantumCircuit(25)
	# test value
	l = [0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1]
	for i in range(25):
		if l[i] == 1:
			circuit.x(i)
	pi(circuit)
	circuit.measure_all()
	#print(circuit.decompose())
	#print("circuit depth:")
	#print(circuit.decompose().depth())
	#print(circuit.decompose().count_ops())
	run_circuit_statevector(circuit)
	print("  0000111000100110101101000 is the expected value (little endian)")

def test_reverse_pi():
	# TESTING PI
	# Testing value to check that the permutation is operating correctly
	# Value at index:
	# [0, 1,  2,  3,  4, 5,  6,  7, 8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
	# should receive the value at index:
	# [0, 15, 5, 20, 10, 6, 21, 11, 1, 16, 12,  2, 17,  7, 22, 18,  8, 23, 13,  3, 24, 14,  4, 19,  9]
	# (that is, qubit at position 1 gets the value of the qubit in position 15
	# 			qubit at position 2 gets the value of the qubit in position 5, 
	#			...)
	print("Test reverse pi: ")
	circuit = QuantumCircuit(25)
	# test value
	l = [0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1]
	for i in range(25):
		if l[i] == 1:
			circuit.x(i)
	pi(circuit)
	reverse_pi(circuit)
	circuit.measure_all()
	#print(circuit.decompose())
	#print("circuit depth:")
	#print(circuit.decompose().depth())
	#print(circuit.decompose().count_ops())
	run_circuit_statevector(circuit)
	print("  1011100000011000001001110 is the expected value")

def test_chi_line():
	print("Test chi line: ")
	circuit = QuantumCircuit(25)
	l = [0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1]
	for i in range(25):
		if l[i] == 1:
			circuit.x(i)
	column = 1
	chi_line(circuit, column)
	circuit.measure_all()
	#print(circuit)
	#print(circuit.decompose())
	#print(circuit.decompose().depth())
	#print(circuit.decompose().count_ops())
	#print(circuit.decompose().decompose().count_ops())
	run_circuit_statevector(circuit)
	print("  1011100000011001001001110 is the expected value (little endian) for column 1")

def test_reverse_chi_line():
	print("Test reverse chi line: ")
	circuit = QuantumCircuit(25)
	l = [0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1]
	for i in range(25):
		if l[i] == 1:
			circuit.x(i)
	column = 0
	chi_line(circuit, column)
	reverse_chi_line(circuit, column)
	circuit.measure_all()
	#print(circuit.decompose())
	run_circuit_statevector(circuit)
	print("  1011100000011000001001110 is the expected value")

def test_chi():
	print("Test chi: ")
	circuit = QuantumCircuit(25)
	l = [0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1]
	for i in range(25):
		if l[i] == 1:
			circuit.x(i)
	chi(circuit)
	circuit.measure_all()
	#print(circuit)
	#print(circuit.decompose().depth())
	#print(circuit.decompose().count_ops())
	#print(circuit.decompose().decompose().depth())
	#print(circuit.decompose().decompose().count_ops())	
	#print(circuit.decompose().decompose().decompose().count_ops())
	run_circuit_statevector(circuit)
	print("  1001100000011011001011110 is the expected value (little endian)")

def test_reverse_chi():
	print("Test reverse chi: ")
	circuit = QuantumCircuit(25)
	l = [0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1]
	for i in range(25):
		if l[i] == 1:
			circuit.x(i)
	chi(circuit)
	reverse_chi(circuit)
	circuit.measure_all()
	#print(circuit.decompose())
	#print("circuit depth:")
	#print(circuit.decompose().depth())
	#print(circuit.decompose().count_ops())
	run_circuit_statevector(circuit)
	print("  1011100000011000001001110 is the expected value")

def test_iota():
	print("Test iota: ")
	circuit = QuantumCircuit(25)
	l = [0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1]
	for i in range(25):
		if l[i] == 1:
			circuit.x(i)
	round_nb = 21
	iota(circuit, round_nb)
	circuit.measure_all()
	#print(circuit.decompose())
	#print("circuit depth:")
	#print(circuit.decompose().depth())
	#print(circuit.decompose().count_ops())
	run_circuit_statevector(circuit)
	print("  1011100000011000001001111 is the expected value for round number 21")

def test_reverse_iota():
	print("Test reverse iota: ")
	circuit = QuantumCircuit(25)
	l = [0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1]
	for i in range(25):
		if l[i] == 1:
			circuit.x(i)
	round_nb = 21
	iota(circuit, round_nb)
	reverse_iota(circuit, round_nb)
	circuit.measure_all()
	#print(circuit.decompose())
	#print("circuit depth:")
	#print(circuit.decompose().depth())
	#print(circuit.decompose().count_ops())
	run_circuit_statevector(circuit)
	print("  1011100000011000001001110 is the expected value")

def test_one_round():
	print("Test one round: ")
	circuit = QuantumCircuit(25) 
	l = [0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1]
	for i in range(25):
		if l[i] == 1:
			circuit.x(i)
	round_nb = 1
	one_round(circuit, round_nb)
	circuit.measure_all()
	#print(circuit.decompose())
	#print(circuit.decompose().decompose().depth())
	#print(circuit.decompose().decompose().count_ops())
	run_circuit_statevector(circuit)
	print("  0111011010011010000101011 is the expected value for round number 1")

def test_reverse_one_round():
	print("Test reverse one round: ")
	circuit = QuantumCircuit(25) 
	l = [0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1]
	for i in range(25):
		if l[i] == 1:
			circuit.x(i)
	round_nb = 1
	one_round(circuit, round_nb)
	reverse_one_round(circuit, round_nb)
	circuit.measure_all()
	#print(circuit.decompose())
	#print(circuit.depth())
	#print(circuit.count_ops())
	run_circuit_statevector(circuit)
	print("  1011100000011000001001110 is the expected value")

def test_twelve_rounds():
	print("Test twelve rounds: ")
	circuit = QuantumCircuit(25) 
	l = [0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1]
	for i in range(25):
		if l[i] == 1:
			circuit.x(i)
	for i in range(12):
		one_round(circuit, i+1)
	circuit.measure_all()
	#print(circuit.decompose())
	#print(circuit.decompose().decompose().depth())
	#print(circuit.decompose().decompose().count_ops())
	run_circuit_statevector(circuit)
	print("  0100100101110001000011011 is the expected value")

def test_grover_keccak(rate, input_size, target, nb_rounds=1, nb_iterations = 0, nb_shots = 1):
	# For real applications in the context of passwords input_size = output_size = r the rate of Keccak
	# target value is passed in little endian, that is q_{output_size} ... q_1 q_0
	# Ideally r should be a factor of  8 
	circuit = circuit_grover_on_keccak(rate, input_size, target, nb_rounds, nb_iterations)
	#get_gate_count(circuit, ['ccx', 'cx', 'x', 'h', 'p'])
	run_circuit_statevector(circuit, nb_shots)

def test_tweaked_grover_keccak(rate, input_size, target, nb_rounds=1, nb_iterations = 0, nb_shots = 1):
	assert rate > input_size + 1 # we need space for the padding
	circuit = QuantumCircuit(25, input_size) 
	# Insert constraints (010.....) in little-endian
	circuit.x(6)
	# Put input qubits in superposition
	for i in range(input_size-3):
		circuit.h(i)
	# Add the padding
	circuit.x(input_size)
	circuit.x(rate-1)
	oracle = oracle_circuit(target, nb_rounds) 
	reflection_qubits = list(range(input_size-3))
	grover_op = grover_operator(oracle, reflection_qubits = reflection_qubits, insert_barriers=True)
	iterations = optimal_nb_iterations(input_size-3, len(target)) 
	print(iterations)
	circuit.compose(grover_op.power(iterations), inplace = True)
	measure_result(circuit, input_size)
	run_circuit_statevector(circuit, nb_shots)

def test_grover_input_size_and_rate_variations():
	print(" Demo for Grover's algorithm on Keccak with variations on the input size and rate")
	print(" For speed reasons, only one round is used for Keccak.")
	
	print("-----------------")
	print("First test: we set the input size at 6 and the rate at 8.")
	print("We start by generating an (input, output) couple for Keccak:")
	generate_input_output('101010', 8, nb_rounds = 1)
	#>> 01100100
	print("We have a (input, output) couple: (101010, 01100100).")
	print("We now apply Grover's algorithm to recover the pre-images of 01100100.")
	print("This might take a while on CPU...")
	test_grover_keccak(8, 6, '01100100', nb_rounds = 1, nb_shots = 10)
 	#>> {'010010': 1, '001100': 1, '101000': 1, '011011': 1, '000011': 1, '001011': 2, '101010': 3}
	print("The input 101010 does appear in the measured pre-images.")

	print("-----------------")
	print("Second test: we set the input size at 8 and the rate at 16.")
	print("We start by generating an (input, output) couple for Keccak:")
	generate_input_output('01010101', 16, nb_rounds = 1)
	#>0100100111001010
	print("We have a (input, output) couple: (01010101, 0100100111001010).")
	print("We now apply Grover's algorithm to recover the pre-images of 0100100111001010.")
	print("This might take a while on CPU...")
	test_grover_keccak(16, 8, '0100100111001010', 1, nb_shots = 10)
	print("The input 01010101 does appear in the measured pre-images.")

	print("-----------------")
	print("Third test: we set the input size at 8 and the rate at 25.")
	print("We start by generating an (input, output) couple for Keccak:")
	generate_input_output('01010101', 25, nb_rounds = 1)
	#>0110011100100100100101111
	print("We have a (input, output) couple: (01010101, 0110011100100100100101111).")
	print("We now apply Grover's algorithm to recover the pre-images of 0110011100100100100101111.")
	print("This might take a while on CPU...")
	test_grover_keccak(25, 8, '0110011100100100100101111', 1, nb_shots = 10)
	print("The input 01010101 does appear in the measured pre-images.")
	
	print("-----------------")
	print("Fourth test: we set the input size at 4 and the rate at 25.")
	print("We start by generating an (input, output) couple for Keccak:")
	generate_input_output('1010', 25)
	#>0100010100000000101011110
	print("We have a (input, output) couple: (1010, 0100010100000000101011110).")
	print("We now apply Grover's algorithm to recover the pre-images of 0100010100000000101011110.")
	print("This might take a while on CPU...")
	test_grover_keccak(25, 4, '0100010100000000101011110', 1, nb_shots = 10)
	#> {'1010': 10}, 3 iterations
	print("The input 1010 does appear in the measured pre-images.")

# Demos
def demo_grover_on_keccak_one_round():
	# One round for Keccak, rate is 8, input size is 6.
	# One round can be executed on a laptop emulator with a bit of patience.
	# For more than one round, we recommend using GPUs
	print(" Demo for Grover's algorithm on Keccak with one round.")
	print(" For speed reasons, only one round is used for Keccak.")
	print(" We set the input size at 6 and the rate at 8.")
	print("We start by generating an (input, output) couple for Keccak:")
	generate_input_output('101010', 8, nb_rounds = 1)
	#>> 01100100. 
	print("We have a (input, output) couple: (101010, 01100100).")
	print("We now apply Grover's algorithm to recover the pre-images of 01100100.")
	print("This might take a while on CPU...")
	test_grover_keccak(8, 6, '01100100', nb_rounds = 1, nb_shots = 10)
	#>> {'101000': 1, '000011': 1, '011100': 2, '101010': 3, '100010': 3}
	print("We have found our initial input, 101010, and another probable one, 100010.")
	print("Let's test if 01100100 is indeed the image of 100010.")
	generate_input_output('100010', 8, nb_rounds = 1)
	#>> 01100100
	print("It is!")
	print("The answer measured twice is not correct though.")
	generate_input_output('011100', 8, nb_rounds = 1)
	#>> 00100001

def demo_grover_on_keccak_two_rounds():
	# Two round for Keccak, rate is 8, input size is 6.
	# Two round can be executed on a laptop emulator with patience.
	# GPUs are recommended though.
	print(" Demo for Grover's algorithm on Keccak with two rounds.")
	print(" For speed reasons, only two rounds are used for Keccak.")
	print(" We set the input size at 6 and the rate at 8.")
	print("We start by generating an (input, output) couple for Keccak:")
	generate_input_output('101010', 8, nb_rounds = 2)
	#>> 00000010
	print("We have a (input, output) couple: (101010, 00000010).")
	print("We now apply Grover's algorithm to recover the pre-images of 00000010.")
	print("This might take a while on CPU...")
	test_grover_keccak(8, 6, '00000010', nb_rounds = 2, nb_shots = 10)
 	#>> {'010010': 1, '001100': 1, '101000': 1, '011011': 1, '000011': 1, '001011': 2, '101010': 3}
	print("We have found our initial input, 101010, and another probable one, 001011.")
	print("Let's test if 00000010 is indeed the image of 001011.")
	generate_input_output('001011', 8, nb_rounds = 2)
	#>> 00000010
	print("It is!")

def demo_grover_on_keccak_twelve_rounds():
	# Twelve round for Keccak f(25), rate is 8, input size is 6.
	# GPUs are recommended.
	print(" Demo for Grover's algorithm on Keccak with twelve rounds.")
	print(" We set the input size at 8 and the rate at 16.")
	print("We start by generating an (input, output) couple for Keccak:")
	generate_input_output('01001101', 16, nb_rounds = 12, nb_shots = 1)
 	#>> 1110001111011011
	print("We have a (input, output) couple: (01001101, 1110001111011011).")
	print("We now apply Grover's algorithm to recover the pre-images of 1110001111011011.")
	print("This might take a while on CPU...")
	test_grover_keccak(8, 6, '1110001111011011', nb_rounds = 12, nb_shots = 10)

def demo_password_cracking_one_round():
	print("M = 01001101 in ASCII.")
	generate_input_output('01001101', 16, nb_rounds = 1, nb_shots = 1)
	#>> 0111000111011100
	print("The image of M through Keccak-f(25) with one round (for speed) is 0111000111011100.")
	print("Gate count to find a pre-image of 0111000111011100 without assuming upper-case:")
	circuit_no_assumption = circuit_grover_on_keccak(16, 8, '0111000111011100', nb_rounds = 1)
	get_gate_count(circuit_no_assumption, ['ccx', 'cx', 'x', 'h', 'p'])
	print("Computing a pre-image with Grover...")
	test_grover_keccak(16, 8, '0111000111011100', nb_rounds = 1, nb_shots = 10)
	print("Found with 16 iterations: {'01001101': 10}")
	print("Gate count to find a pre-image of 0111000111011100 assuming upper-case:")		
	gate_count_tweaked_grover_keccak(16, 8, '0111000111011100', nb_rounds = 1, nb_shots = 10)
	print("Computing a pre-image with Grover assuming upper-case...")
	test_tweaked_grover_keccak(16, 8, '0111000111011100', nb_rounds = 1, nb_shots = 10)
	print("Found with 4 iterations: {'01001101': 10}")

	#m = 01101101 in ASCII
	#generate_input_output('01101101', 16, nb_rounds = 1, nb_shots = 1)
	#>> 0111000100111011
	#test_grover_keccak(16, 8, '0111000100111011', nb_rounds = 1)

def demo_password_cracking_twelve_rounds():
	print("WATCH OUT: GPUs recommended for speed.")
	print("M = 01001101 in ASCII.")
	generate_input_output('01001101', 16, nb_rounds = 12, nb_shots = 1)
	#>> 1110001111011011
	print("The image of M through Keccak-f(25) with twelve rounds is 1110001111011011.")
	print("Gate count to find a pre-image of 1110001111011011 without assuming upper-case:")
	circuit_no_assumption = circuit_grover_on_keccak(16, 8, '1110001111011011', nb_rounds = 12)
	get_gate_count(circuit_no_assumption, ['ccx', 'cx', 'x', 'h', 'p'])
	print("Computing a pre-image with Grover...")
	test_grover_keccak(16, 8, '1110001111011011', nb_rounds = 12, nb_shots = 10)
	print("Found with 16 iterations.")
	print("Gate count to find a pre-image of 1110001111011011 assuming upper-case:")		
	gate_count_tweaked_grover_keccak(16, 8, '1110001111011011', nb_rounds = 12, nb_shots = 10)
	print("Computing a pre-image with Grover assuming upper-case...")
	test_tweaked_grover_keccak(16, 8, '1110001111011011', nb_rounds = 12, nb_shots = 10)
	print("Found with 4 iterations.")
	

#test_parity()
#test_add_parity()
#test_theta()
#test_reverse_theta()
#test_pi()
#test_reverse_pi()
#test_chi_line()
#test_reverse_chi_line()
#test_chi()
#test_reverse_chi()
#test_iota()
#test_reverse_iota()
#test_one_round()
#test_reverse_one_round()
#test_twelve_rounds()
#test_grover_input_size_and_rate_variations()

#gate_counts_keccak()
#gate_count_grover_keccak(16, 8, '10101010', nb_rounds=12)

#demo_grover_on_keccak_one_round() # Should take about ten minutes with CPU, instantaneous with GPUs
#demo_grover_on_keccak_two_rounds() # Ok on CPU, but GPUs recommended
#demo_grover_on_keccak_twelve_rounds() # Very slow on CPU, but GPUs highly recommended for speed considerations
#demo_password_cracking_one_round() # Ok on CPU, but GPUs recommended
#demo_password_cracking_twelve_rounds() # Very slow on CPU, but GPUs highly recommended for speed considerations


