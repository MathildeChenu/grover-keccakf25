# Author: Mathilde Chenu 
# Date: March 2026
# Implementation of Keccak-F(25) 
# Uses a working register of 25 qubits to keep the internal 
# state. Computations are performed in-place.
# The Grover part works for input up to 23 qubits (2 qubits needed for padding). 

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

#theta
def parity(circuit, column_index, target_index):
	# Computes the parity of the column at column_index 
	# and adds it to the qubit at target_index
	# [i, j] in a table representation corresponds to  [5*i + j] in a list
	for i in range(5):
		circuit.cx(5*i + column_index, target_index)

def add_parity(circuit, parity_column, target_column):
	# Computes the parity of the column at column_index 
	# and adds it to the qubits of the column at target_column
	for i in range(5):
		parity(circuit, parity_column, 5*i + target_column)

def theta(circuit):
	# Computes the theta circuit on the internal state. 
	# In-place computation, no ancillary qubit.
	add_parity(circuit, 3, 4)
	add_parity(circuit, 2, 3)
	add_parity(circuit, 1, 2)
	add_parity(circuit, 0, 1)
	add_parity(circuit, 0, 4)
	#Updating C0 with par(C4_init) = par(C1) + par(C2) + par(C3) + par(C4)
	add_parity(circuit, 1, 0)
	add_parity(circuit, 2, 0)
	add_parity(circuit, 3, 0)
	add_parity(circuit, 4, 0)
	#Now C0 = C0_init + par(C4_init)
	#Updating C2 with par(C3_init) = par(C0) + par(C4)
	add_parity(circuit, 0, 2)
	add_parity(circuit, 4, 2)
	#Now C2 = C2_init + par(C1_init) + par(C3_init)
	#Updating C0 with par(C1_init) = par(C2) + par(C3)
	add_parity(circuit, 2, 0)
	add_parity(circuit, 3, 0)
	#Now C0 = C0_init + par(C4_init) + par(C1_init)
	#Updating C3 with par(C4_init) = par(C0) + par(C1)
	add_parity(circuit, 0, 3)
	add_parity(circuit, 1, 3)
	#Now C3 = C3_init + par(C2_init) + par(C4_init)
	#Updating C1 with par(C2_init) = par(C0) + par(C2) + par(C4)
	add_parity(circuit, 0, 1)
	add_parity(circuit, 2, 1)
	add_parity(circuit, 4, 1)
	#Now C1 = C1_init + par(C0_init) + par(C2_init)

def reverse_theta(circuit):
	# Computes the reversed theta operation on the internal state. 
	# In-place computation, no ancillary qubit.
	add_parity(circuit, 4, 1)	
	add_parity(circuit, 2, 1)
	add_parity(circuit, 0, 1)
	add_parity(circuit, 1, 3)
	add_parity(circuit, 0, 3)
	add_parity(circuit, 3, 0)	
	add_parity(circuit, 2, 0)
	add_parity(circuit, 4, 2)
	add_parity(circuit, 0, 2)
	add_parity(circuit, 4, 0)
	add_parity(circuit, 3, 0)
	add_parity(circuit, 2, 0)
	add_parity(circuit, 1, 0)
	add_parity(circuit, 0, 4)
	add_parity(circuit, 0, 1)
	add_parity(circuit, 1, 2)
	add_parity(circuit, 2, 3)
	add_parity(circuit, 3, 4)

#pi
def pi(circuit):
	# Computes the pi circuit.
	# In-place internal state modification using swaps. 
	# No ancilliary qubit required.
	# The value at indices [i, j] in a table representation corresponds to  [5*i + j] in a list of qubits
	i = 1
	j = 0
	for k in range(22):
		circuit.swap(5*j + ((2*i + 3*j)%5), 5*i+j)
		tmp = j
		j = i
		i = ((tmp - 3*i)*3)%5
	#Last loop
	circuit.swap(5*j + ((2*i + 3*j)%5), 5*i+j)

def reverse_pi(circuit):
	# Computes the reverse pi circuit. 
	# In-place table modification using swaps. 
	# No ancilliary qubit required.
	# The value at indices [i, j] in a table representation corresponds to  [5*i + j] in a list of qubits
	i = 2
	j = 1
	circuit.swap(5*j + ((2*i + 3*j)%5), 5*i+j)
	for k in range(22):
		tmp = j
		j = (2*i - 2*j)%5
		i = tmp
		circuit.swap(5*j + ((2*i + 3*j)%5), 5*i+j)

#chi
def chi_line(circuit, line_index):
	# Computes the chi operation on one line of the internal state
	circuit.mcx([line_index*5 + 1, line_index*5 + 2], target_qubit = line_index*5, ctrl_state = '10') # qiskit is in big endian
	circuit.mcx([line_index*5 + 3, line_index*5 + 4], target_qubit = line_index*5 + 2, ctrl_state = '10')
	circuit.mcx([line_index*5, line_index*5 + 1], target_qubit = line_index*5 + 4, ctrl_state = '10')
	circuit.mcx([line_index*5 + 2, line_index*5 + 3], target_qubit = line_index*5 + 1, ctrl_state = '10')
	circuit.mcx([line_index*5 + 1, line_index*5 + 2], target_qubit = line_index*5, ctrl_state = '10')
	circuit.mcx([line_index*5 + 4, line_index*5], target_qubit = line_index*5 + 3, ctrl_state = '10')
	circuit.mcx([line_index*5 + 1, line_index*5 + 2], target_qubit = line_index*5, ctrl_state = '10')

def chi(circuit):
	# Computes the chi circuit
	for i in range(5):
		chi_line(circuit, i)

def reverse_chi_line(circuit, line_index):
	# Computes the chi operation on one line of the internal state
	circuit.mcx([line_index*5 + 1, line_index*5 + 2], target_qubit = line_index*5, ctrl_state = '10')
	circuit.mcx([line_index*5 + 4, line_index*5], target_qubit = line_index*5 + 3, ctrl_state = '10')
	circuit.mcx([line_index*5 + 1, line_index*5 + 2], target_qubit = line_index*5, ctrl_state = '10')
	circuit.mcx([line_index*5 + 2, line_index*5 + 3], target_qubit = line_index*5 + 1, ctrl_state = '10')
	circuit.mcx([line_index*5, line_index*5 + 1], target_qubit = line_index*5 + 4, ctrl_state = '10')
	circuit.mcx([line_index*5 + 3, line_index*5 + 4], target_qubit = line_index*5 + 2, ctrl_state = '10')
	circuit.mcx([line_index*5 + 1, line_index*5 + 2], target_qubit = line_index*5, ctrl_state = '10') # qiskit is in big endian

def reverse_chi(circuit):
	# Computes the reversed chi circuit
	for i in reversed(range(5)):
		reverse_chi_line(circuit, i)

#iota
def iota(circuit, round_nb):
	# Computes the iota circuit
	# The rounds for which the round constant is 
	# odd is kept in the list
	if round_nb in {1, 5, 6, 7, 8, 11, 13, 14, 15, 16, 17, 21, 23}:
		circuit.x(0)

def reverse_iota(circuit, round_nb):
	# Reverse iota circuit. Iota is its own inverse.
	iota(circuit, round_nb)

#round
def one_round(circuit, round_nb):
	# Performs one round of Keccak : iota o chi o pi o theta
	theta(circuit)
	pi(circuit)
	chi(circuit)
	iota(circuit, round_nb)

def reverse_one_round(circuit, round_nb):
	# Performs one reversed round of Keccak f(25) : theta o pi o chi o iota
	reverse_iota(circuit, round_nb)
	reverse_chi(circuit)
	reverse_pi(circuit)
	reverse_theta(circuit)

#Keccak
def generate_input_output(input_str, rate, nb_rounds = 1, nb_shots = 1):
	# Returns the hash of input_str.
	print('input is: ', input_str)
	input_size = len(input_str)
	assert rate > input_size + 1
	circuit = QuantumCircuit(27, rate)
	# Encode the input in the circuit
	rev_input = input_str[::-1]
	for i in range(input_size):
		if int( rev_input[i] ) == 1:
			circuit.x(i)
	# Add the padding
	circuit.x(input_size)
	circuit.x(rate-1)
	for j in range(nb_rounds):
		one_round(circuit, j+1)
	for i in range(rate):
		circuit.measure(i, i)
	run_circuit_statevector(circuit, nb_shots)

#Grover's oracle
def mark_state(circuit, target):
	# Appends the selection circuit corresponding to the target
	# In-place implementation using multicontrolled Z gate.
	num_qubits = len(target)
	# Flip target bit-string to match Qiskit little endian ordering
	rev_target = target[::-1]
	# Find the indices of all the '0' elements in bit-string
	zero_inds = [ 
		index 
		for index in range(num_qubits)
		if rev_target.startswith("0", index)
	]
	# Add a multi-controlled Z-gate with pre- and post-applied X-gates (open-controls)
	# where the target bit-string has a '0' entry
	if zero_inds:
		circuit.x(zero_inds)
	circuit.compose(MCMTGate(ZGate(), num_qubits - 1, 1), inplace=True) #Having inplace set to False gives less accurate results
	if zero_inds:
		circuit.x(zero_inds)

def oracle_circuit(target, nb_rounds=1):
	# Create and returns a circuit implementing Grover's oracle
	oracle = QuantumCircuit(25)
	l_qubits = list(range(len(target)))
	for j in range(nb_rounds):
		one_round(oracle, j+1)
	mark_state(oracle, target)
	for j in reversed(range(nb_rounds)):
		reverse_one_round(oracle, j+1)
	# print("Oracle Gate count")
	# get_gate_count(oracle)
	return oracle

def optimal_nb_iterations(input_size, target_size):
	# Computes the number of iterations that maximises the probability of measuring the right answer 
	diff = max(0, input_size - target_size) # only useful when target_size is smaller than input_size
	N = 2**input_size # number of possible states
	M = 2**diff # number of acceptable states
	iterations = math.floor( math.pi / 4 * math.sqrt( N / M ) )
	return iterations

def circuit_initialisation(rate, input_size):
	# Creates and returns a circuit corresponding to Grover's initialisation
	assert rate > input_size + 1 # we need space for the padding
	circuit = QuantumCircuit(25, input_size) 
	# Put input qubits in superposition
	for i in range(input_size):
		circuit.h(i)
	# Add the padding
	circuit.x(input_size)
	circuit.x(rate-1)
	return circuit

def grover_one_iteration(circuit, oracle, input_size):
	# Appends Grover's oracle and Grover's diffusion operator 
	# to the circuit for one iteration.	
	# /!\ The diffusion operator is only applied to the qubits 
	# initially in superposition, not to all qubits.
	reflection_qubits = list(range(input_size))
	grover_op = grover_operator(oracle, reflection_qubits = reflection_qubits, insert_barriers=True)
	iterations = 1
	circuit.compose(grover_op.power(iterations), inplace = True)

def grover_optimal_iteration(circuit, oracle, input_size, target):
	# # Appends Grover's oracle and Grover's diffusion operator 
	# to the circuit for the optimal number of iterations.
	# /!\ The diffusion operator is only applied to the qubits 
	# initially in superposition, not to all qubits.
	reflection_qubits = list(range(input_size))
	grover_op = grover_operator(oracle, reflection_qubits = reflection_qubits, insert_barriers=True)
	iterations = optimal_nb_iterations(input_size, len(target)) 
	circuit.compose(grover_op.power(iterations), inplace = True)

def measure_result(circuit, input_size):
	# Add the measurement to the circuit. 
	for i in range(input_size):
		circuit.measure(i, i)

def circuit_grover_on_keccak(rate, input_size, target, nb_rounds=1, nb_iterations=0):
	# Creates and returns the Grover's algorithm circuit for Keccak f(25)
	# Any nb_iterations != 1 will trigger the optimal number of iterations
	assert rate >= len(target)
	circuit = circuit_initialisation(rate, input_size)
	oracle = oracle_circuit(target, nb_rounds) 
	if nb_iterations == 1:
		grover_one_iteration(circuit, oracle, input_size)
	else:
		grover_optimal_iteration(circuit, oracle, input_size, target)
	measure_result(circuit, input_size)
	return circuit

# Gate count options
def get_gate_count(circuit, basis):
	# Computes the number of gates used in the specified gate basis 
	# after transpile step.
	sim_cpu = AerSimulator(method='statevector', device='CPU') 
	pm = generate_preset_pass_manager(backend = sim_cpu, optimization_level = 0)
	circuit_sim = transpile(circuit, sim_cpu, basis_gates = basis)
	#print(circuit_sim.decompose())
	print(circuit_sim.count_ops())
	print('Depth: ', circuit_sim.depth())

def gate_counts_keccak():
	physical_basis = ['sx', 'cz', 'rz', 'x']
	logical_basis = ['ccx', 'cx', 'x', 'h', 'p']
	print("Test gate counts: ")

	print("Theta: ")
	circuit_theta = QuantumCircuit(25)
	theta(circuit_theta)
	print("Logical gate count before transpile for one iteration")
	print(circuit_theta.decompose().count_ops())
	print("Depth: ", circuit_theta.decompose().depth())
	print("Logical gate count for one iteration:")
	get_gate_count(circuit_theta, logical_basis)
	print("Physical gate count for one iteration:")
	get_gate_count(circuit_theta, physical_basis)
	print("-----------")

	print("Reverse theta: ")
	circuit_reverse_theta = QuantumCircuit(25)
	reverse_theta(circuit_reverse_theta)
	print("Logical gate count before transpile for one iteration")
	print(circuit_reverse_theta.decompose().count_ops())
	print("Depth: ", circuit_reverse_theta.decompose().depth())
	print("Logical gate count for one iteration:")
	get_gate_count(circuit_reverse_theta, logical_basis)
	print("Physical gate count for one iteration:")
	get_gate_count(circuit_reverse_theta, physical_basis)
	print("-----------")

	print("Pi: ")
	circuit_pi = QuantumCircuit(25)
	pi(circuit_pi)
	print("Logical gate count before transpile for one iteration")
	print(circuit_pi.decompose().count_ops())
	print("Depth: ", circuit_pi.decompose().depth())
	print("Logical gate count for one iteration:")
	get_gate_count(circuit_pi, logical_basis)
	print("Physical gate count for one iteration:")
	get_gate_count(circuit_pi, physical_basis)
	print("-----------")

	print("Reverse pi: ")
	circuit_reverse_pi = QuantumCircuit(25)
	reverse_pi(circuit_reverse_pi)
	print("Logical gate count before transpile for one iteration")
	print(circuit_reverse_pi.decompose().count_ops())
	print("Depth: ", circuit_reverse_pi.decompose().depth())
	print("Logical gate count for one iteration:")
	get_gate_count(circuit_reverse_pi, logical_basis)
	print("Physical gate count for one iteration:")
	get_gate_count(circuit_reverse_pi, physical_basis)
	print("-----------")

	print("Chi: ")
	circuit_chi = QuantumCircuit(25)
	chi(circuit_chi)
	print("Logical gate count before transpile for one iteration")
	print(circuit_chi.decompose().count_ops())
	print("Depth: ", circuit_chi.decompose().depth())
	print("Logical gate count for one iteration:")
	get_gate_count(circuit_chi, logical_basis)
	print("Physical gate count for one iteration:")
	get_gate_count(circuit_chi, physical_basis)
	print("-----------")

	print("Reverse_chi: ")
	circuit_reverse_chi = QuantumCircuit(25)
	reverse_chi(circuit_reverse_chi)
	print("Logical gate count before transpile for one iteration")
	print(circuit_reverse_chi.decompose().count_ops())
	print("Depth: ", circuit_reverse_chi.decompose().depth())
	print("Logical gate count for one iteration:")
	get_gate_count(circuit_reverse_chi, logical_basis)
	print("Physical gate count for one iteration:")
	get_gate_count(circuit_reverse_chi, physical_basis)
	print("-----------")

	print("Iota: ")
	circuit_iota = QuantumCircuit(25)
	iota(circuit_iota, 1)
	print("Logical gate count before transpile for one iteration")
	print(circuit_iota.decompose().count_ops())
	print("Depth: ", circuit_iota.decompose().depth())
	print("Logical gate count for one iteration:")
	get_gate_count(circuit_iota, logical_basis)
	print("Physical gate count for one iteration:")
	get_gate_count(circuit_iota, physical_basis)
	print("-----------")

	print("One round: ")
	circuit_one_round = QuantumCircuit(25)
	one_round(circuit_one_round, 1)
	print("Logical gate count before transpile for one iteration")
	print(circuit_iota.decompose().count_ops())
	print("Depth: ", circuit_iota.decompose().depth())
	print("Logical gate count for one iteration:")
	get_gate_count(circuit_iota, logical_basis)
	print("Physical gate count for one iteration:")
	get_gate_count(circuit_iota, physical_basis)
	print("-----------")

	print("Reverse one round: ")
	circuit_reverse_one_round = QuantumCircuit(25)
	reverse_one_round(circuit_reverse_one_round, 1)
	print("Logical gate count before transpile for one iteration")
	print(circuit_iota.decompose().count_ops())
	print("Depth: ", circuit_iota.decompose().depth())
	print("Logical gate count for one iteration:")
	get_gate_count(circuit_iota, logical_basis)
	print("Physical gate count for one iteration:")
	get_gate_count(circuit_iota, physical_basis)
	print("-----------")

	print("Twelve rounds: ")
	circuit_twelve_rounds = QuantumCircuit(25)
	for i in range(12):
		one_round(circuit_twelve_rounds, i+1)
	print("Logical gate count before transpile for one iteration")
	print(circuit_iota.decompose().count_ops())
	print("Depth: ", circuit_iota.decompose().depth())
	print("Logical gate count for one iteration:")
	get_gate_count(circuit_iota, logical_basis)
	print("Physical gate count for one iteration:")
	get_gate_count(circuit_iota, physical_basis)
	print("-----------")

	print("Reverse twelve rounds: ")
	circuit_reverse_twelve_rounds = QuantumCircuit(25)
	for i in reversed(range(12)):
		reverse_one_round(circuit_reverse_twelve_rounds, i+1)
	print("Logical gate count before transpile for one iteration")
	print(circuit_iota.decompose().count_ops())
	print("Depth: ", circuit_iota.decompose().depth())
	print("Logical gate count for one iteration:")
	get_gate_count(circuit_iota, logical_basis)
	print("Physical gate count for one iteration:")
	get_gate_count(circuit_iota, physical_basis)
	print("-----------")

def gate_count_grover_keccak(rate, input_size, target, nb_rounds=1):
	physical_basis = ['sx', 'cz', 'rz', 'x']
	logical_basis = ['ccx', 'cx', 'x', 'h', 'p']
	oracle = oracle_circuit(target, nb_rounds) 
	print("Logical gate count before transpile for oracle")
	print(oracle.decompose().count_ops())
	print("Depth: ", oracle.decompose().depth())
	print("Logical gate count for oracle")
	get_gate_count(oracle, logical_basis)
	print("Physical gate count for oracle:")
	get_gate_count(oracle, physical_basis)
	print("-----------")

	circuit_one_iteration = circuit_grover_on_keccak(rate, input_size, target, nb_rounds, 1)
	print("Logical gate count before transpile for one iteration")
	print(circuit_one_iteration.decompose().count_ops())
	print("Depth: ", circuit_one_iteration.decompose().depth())
	print("Logical gate count for one iteration:")
	get_gate_count(circuit_one_iteration, logical_basis)
	print("Physical gate count for one iteration:")
	get_gate_count(circuit_one_iteration, physical_basis)
	print("-----------")

	circuit_optimal_iterations = circuit_grover_on_keccak(rate, input_size, target, nb_rounds, 1)
	print("Logical gate count before transpile for optimal number of iteration")
	print(circuit_optimal_iterations.decompose().count_ops())
	print("Depth: ", circuit_optimal_iterations.decompose().depth())
	print("Logical gate count for optimal number of iterations:")
	get_gate_count(circuit_optimal_iterations, logical_basis)
	print("Physical gate count for optimal number of iterations:")
	get_gate_count(circuit_optimal_iterations, physical_basis)
	print("-----------")

def gate_count_tweaked_grover_keccak(rate, input_size, target, nb_rounds=1, nb_iterations = 0, nb_shots = 1):
	assert rate > input_size + 1 # we need space for the padding
	circuit = QuantumCircuit(25, input_size) 
	# Insert constraints (010.....) in little-endian
	# circuit.x(6)
	# Insert constraints (0011....) in little-endian	
	circuit.x(5)
	circuit.x(4)
	# Put input qubits in superposition
	for i in range(input_size-4):
		circuit.h(i)
	# Add the padding
	circuit.x(input_size)
	circuit.x(rate-1)
	oracle = oracle_circuit(target, nb_rounds) 
	reflection_qubits = list(range(input_size-4))
	grover_op = grover_operator(oracle, reflection_qubits = reflection_qubits, insert_barriers=True)
	iterations = optimal_nb_iterations(input_size-4, len(target)) 
	print(iterations)
	circuit.compose(grover_op.power(iterations), inplace = True)
	measure_result(circuit, input_size)
	get_gate_count(circuit, ['ccx', 'cx', 'x', 'h', 'p'])

# Run options
def run_circuit_statevector(circuit, nb_shots=1):
	# Runs the circuit on the AerSimulator using statevector representation 
	# and prints the results.
	sim_cpu = AerSimulator(method='statevector', device='CPU') 
	circuit_sim = transpile(circuit, sim_cpu)
	result = sim_cpu.run(circuit_sim, shots=nb_shots, seed_simulator=12345).result()
	dist = result.get_counts(circuit_sim)
	sorted_dist = {}
	for key in sorted(dist, key=dist.get):
		sorted_dist[key] = dist[key]
	print(sorted_dist)

def run_circuit_custom_gates(circuit, nb_shots=1):
	# Runs the circuit on the AerSimulator using the statevector representation
	# and the physical gates and prints the results.
	sim_cpu = AerSimulator(method='statevector', device='CPU') 
	pm = generate_preset_pass_manager(backend = sim_cpu, optimization_level = 1)
	circuit_sim = transpile(circuit, sim_cpu, basis_gates =['sx', 'cz', 'rz', 'x', 'id'])
	#print(circuit_sim)
	print(circuit_sim.count_ops())

def run_circuit_statevector_gpus(circuit, nb_shots=1):
	# Runs the circuit on the AerSimulator using statevector representation 
	# and prints the results.
	sim = AerSimulator(method='statevector', device='GPU', batched_shots_gpu=True) 
	circuit_sim = transpile(circuit, sim_cpu)
	results = sim.run(circuit_sim, shots=nb_shots, seed_simulator=12345, fusion_threshold=20, blocking_enable=True, blocking_qubits=26).result()
	dist = result.get_counts(circuit_sim)
	sorted_dist = {}
	for key in sorted(dist, key=dist.get):
		sorted_dist[key] = dist[key]
	print(sorted_dist)

def run_circuit_statevector_nodes(circuit, nb_shots=1):
	# To run the circuit with the AerSimulator *on several nodes*, 
	# the transpile step needs to be commented, otherwise the emulator doesn't
	# see the available memory, only the memory available on the first node.
	sim = AerSimulator(method='statevector', device='GPU', batched_shots_gpu=True) 
	#circuit_sim = transpile(circuit, sim) # do not transpile when using several nodes
	results = sim.run(circuit_sim, shots=nb_shots, seed_simulator=12345, fusion_threshold=20, blocking_enable=True, blocking_qubits=26).result()
	dist = results.get_counts(circuit_sim)
	sorted_dist = {}
	for key in sorted(dist, key=dist.get):
		sorted_dist[key] = dist[key]
	print(sorted_dist)

def run_circuit_tensor_network(circuit, nb_shots=1):
	# Runs the circuit on the AerSimulator using tensor network representation 
	# and prints the results.
	sim_cpu = AerSimulator(method='matrix_product_state', device='CPU') 
	circuit_sim = transpile(circuit, sim_cpu)
	result = sim_cpu.run(circuit_sim, shots=nb_shots, seed_simulator=12345).result()
	dist = result.get_counts(circuit_sim)
	sorted_dist = {}
	for key in sorted(dist, key=dist.get):
		sorted_dist[key] = dist[key]
	print(sorted_dist)

def run_circuit_qpu(circuit):
	service = QiskitRuntimeService()
	backend = service.least_busy(simulator=False, operational=True, min_num_qubits=30)
	print(f">>> Backend name: {backend.name}")

	# Convert to an Instruction Set Architecture circuit and layout-mapped observables.
	pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
	isa_circuit = pm.run(circuit)
	print(f">>> Circuit ops (ISA): {isa_circuit.count_ops()}")
	print(f">>> Circuit depth (ISA): {isa_circuit.depth()}")

	# Initialize the sampler
	sampler = Sampler(mode=backend)
	param_values = np.random.rand(circuit.num_parameters)
	job = sampler.run([(isa_circuit, param_values)])
	print(f">>> Job ID: {job.job_id()}")
	print(f">>> Job Status: {job.status()}")

	# Get results
	result = job.result()
	pub_result = result[0]
	dict_result = pub_result.data.meas.get_counts()
    # try to find the depth

    # Trimming the results
	ordered_dict = dict(sorted(dict_result.items(), key=lambda item: item[1], reverse = True))
	trimmed_dict = dict(itertools.islice(ordered_dict.items(),10))
	for k, v in trimmed_dict.items():
		print(k, v)
	return result	

