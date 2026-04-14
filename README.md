# grover-keccakf25

Quantum implementation of Keccak-f(25)
and of Grover's algorithm on Keccak-f(25)
running on both quantum emulators and quantum hardware. <br>
Implementation is in-place and uses 25 qubits. <br>
Tested with Qiskit 2.2.2. <br>
Author: Mathilde Chenu, March 2026. <br>

#### The file keccak_quantum.py contains the main functions:

-for Keccak (theta, pi, chi, iota, one_round) <br>
-for Grover's algorithm (mark_state, oracle, optimal_number_of_iterations, initialisation, grover, measurement, ...) <br>
-to compute the number of logical and physical gates used <br>
-to run the algorithms on emulators and quantum computers. <br>

#### The file test_keccak_quantum.py contains the tests:

-for intermediate functions <br>
-for the gate counts <br>
-for various demo using different parameters depending on your machine computing capabilities. <br>

## Before runnning the code:

Install Python > 3.12 <br>
Install qiskit == 2.2 (virtual environment is recommended) https://quantum.cloud.ibm.com/docs/en/guides/install-qiskit <br>
Install qiskit-aer  <br>

## To run the code with CPU:

Use run_circuit_statevector in the run_circuit function. <br>
Uncomment the tests you want to run on test_keccak_quantum.py <br>
Execute test_keccak_quantum.py <br>

Uncomment demo_grover_on_keccak_one_round() in the test_keccak_quantum.py file and execute test_keccak_quantum. <br>
We recommend starting with one round if you only have a CPU, as computation will be slow. <br>
If you have GPU(s), you can happily move on to testing more rounds much faster. <br>

## To run the code with GPU(s) on a single node:

Install qiskit-aer-gpu-cu11 (there seems to be an incompatibility between qiskit 2 and cuda12: https://github.com/Qiskit/qiskit-aer/issues/2336) <br>
https://pypi.org/project/qiskit-aer-gpu/ <br>
Use run_circuit_statevector_gpus instead of run_circuit_statevector in the run_circuit function<br>

## To run the code with GPU(s) on more than one node:

Install qiskit-aer-gpu-cu11 (there seems to be an incompatibility between qiskit 2 and cuda12: https://github.com/Qiskit/qiskit-aer/issues/2336) <br>
https://pypi.org/project/qiskit-aer-gpu/ <br>
Use run_circuit_statevector_nodes instead of run_circuit_statevector <br>
/!\ The transpile function only sees the memory available on the first node, and will throw an error if it is not large enough without looking for the space available on other nodes. Using several nodes requires getting ride of the transpile. <br>

## To run the code on IBM machines:

You will first need to create an account on IBM Cloud, then create an API key. <br>
Running the code on IBM machines only seems to work from a Jupyter Notebook, but not from the command line (at least I have not been successful in doing so). <br>
Instead we recommand starting a Jupyter Notebook, and add the following lines: <br>
>token='your_token' #generated from IBM Cloud account <br>
>cnr='your_cnr' #also generated from IBM Cloud account <br>
>QiskitRuntimeService.save_account(token=token, instance=cnr, overwrite=True) <br>
>service = QiskitRuntimeService() <br>
You can then happily run your code on the machines by using run_circuit_qpu instead of run_circuit_statevector. <br>
