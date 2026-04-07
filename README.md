# grover-keccakf25

Quantum implementation of Keccak-f(25)
and of Grover's algorithm on Keccak-f(25)
running on both quantum emulators and quantum hardware.
Implementation is in-place and uses 25 qubits.
Uses Qiskit 2.2.2.
Author: Mathilde Chenu, March 2026.

The file keccak_quantum.py contains the main functions:
-for Keccak (theta, pi, chi, iota, one_round)
-for Grover's algorithm (mark_state, oracle, optimal_number_of_iterations, initialisation, grover, measurement, ...)
-to compute the number of logical and physical gates used
-to run the algorithms on emulators and quantum computers.

The file test_keccak_quantum.py contains the tests:
-for intermediate functions
-for the gate counts
-for various demo using different parameters depending on your machine computing capabilities.

## Before runnning the code:
Install Python > 3.12 
Install qiskit > 2.0 and qiskit-aer (virtual environment is recommended)
https://quantum.cloud.ibm.com/docs/en/guides/install-qiskit
Uncomment the tests you want to run on test_keccak_quantum.py
Execute test_keccak_quantum.py

## For a demonstration:
Uncomment demo_grover_on_keccak_one_round() in the test_keccak_quantum.py file and execute test_keccak_quantum. 
We recommend starting with one round if you only have a CPU, as computation will be slow.
If you have GPU(s), you can happily move on to testing more rounds much faster.

## To run the code with GPU(s) on a single node:
Install qiskit-aer-gpu
https://pypi.org/project/qiskit-aer-gpu/
Use run_circuit_statevector_gpus instead of run_circuit_statevector

## To run the code with GPU(s) on more than one node:
Install qiskit-aer-gpu
https://pypi.org/project/qiskit-aer-gpu/
Use run_circuit_statevector_nodes instead of run_circuit_statevector
/!\ The transpile function only sees the memory available on the first node, and will throw an error if it is not large enough without looking for the space available on other nodes. Using several nodes requires getting ride of the transpile. 

## To run the code on IBM machines:
You will first need to create an account on IBM Cloud, then create an API key. 
Running the code on IBM machines only seems to work from a Jupyter Notebook, but not from the command line (at least I have not been successful in doing so).
Instead we recommand starting a Jupyter Notebook, and add the following lines:
>>token='your_token' #generated from IBM Cloud account
>>cnr='your_cnr' #also generated from IBM Cloud account
>>QiskitRuntimeService.save_account(token=token, instance=cnr, overwrite=True)
>>service = QiskitRuntimeService()
You can then happily run your code on the machines by using run_circuit_qpu instead of run_circuit_statevector.
