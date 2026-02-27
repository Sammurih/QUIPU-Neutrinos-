import spinqit
from spinqit import get_basic_simulator, get_compiler, Circuit, BasicSimulatorConfig, GateBuilder, InverseBuilder, get_nmr, NMRConfig
from spinqit import CX, Ry, X, I, P, Rx, Rz
import json
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt

#Different circuits that implement our desired matrix PMNS

#PMNS described by C. A. Argüelles and B. J. P. Jones - DOI: 10.1103/PhysRevResearch.1.033176
#Probably made with qiskit
#Here delta_cp = 0 and 6 specific parameters (different from the original model) are needed
def PMNS_ArguellesJones():
    params = [-0.6031, -2.0125 ,0.7966 ,1.0139 ,0.7053 , 1.3599]
    alpha, beta, gamma, delta, epsilon, zeta = params
    
    builder = GateBuilder(2)
    
    builder.append(Ry, [1], alpha)
    builder.append(Ry, [0], beta)
    builder.append(CX, [0, 1])
    builder.append(Ry, [1], -gamma)
    builder.append(Ry, [0], delta)
    builder.append(CX, [0, 1])
    builder.append(Ry, [1], epsilon)
    builder.append(Ry, [0], zeta)

    return builder.to_gate()


#PMNS designed by Gayatri Singh, Arvind, and Kavita Dorai
#Here they try to minimize the number of CNOT gates needed to achieve our desired matrix
#They use the original parameters of the model 
def PMNS_GayatriArvindKavita(theta12, theta23, theta13, delta):
    builder = GateBuilder(2)
    
    builder.append(Rz, [1], np.pi/2 - delta)
    builder.append(Ry, [0], np.pi/2 - theta12)
    builder.append(Rx, [0], -np.pi/2)
    
    builder.append(CX, [0, 1])
    
    builder.append(Rz, [1], theta12)
    builder.append(Rx, [0], theta13)
    
    builder.append(CX, [0, 1])
    
    builder.append(Rx, [1], theta13 - np.pi/2)
    builder.append(Rz, [0], np.pi/2)
    builder.append(Ry, [1], delta - np.pi/4)
    builder.append(Ry, [0], -np.pi/4)
    
    builder.append(CX, [0, 1])
    
    builder.append(Rz, [1], theta23)
    builder.append(Rx, [0], theta23)
    
    builder.append(CX, [0, 1])
    
    builder.append(Ry, [1], -np.pi/4)
    builder.append(Rx, [0], np.pi/2)
    
    builder.append(Rx, [1], np.pi/2)
    builder.append(Rz, [0], np.pi/4)
    
    return builder.to_gate()

#PMNS that we built at Uniandes - Samuel Murillo, Prof. Andrés Flórez, Prof. Deywis Moreno, and Mauricio Guevara
#Here we use the original parameters of the model
def PMNS_Uniandes(theta12, theta23, theta13, delta):
    builder = GateBuilder(2)
    
    builder.append(X, [1])
    builder.append(CX, [1, 0])
    builder.append(Ry, [0], theta12)
    builder.append(CX, [1, 0])
    builder.append(Ry, [0], -theta12)
    builder.append(X, [1])
    builder.append(P, [1], delta)
    builder.append(X, [0])
    
    builder.append(CX, [0, 1])
    builder.append(Ry, [1], theta13)
    builder.append(CX, [0, 1])
    builder.append(Ry, [1], -theta13)
    builder.append(P, [1], -delta)
    builder.append(X, [0])
    builder.append(CX, [1, 0])

    builder.append(CX, [0, 1])
    builder.append(Ry, [1], theta23)
    builder.append(CX, [0, 1])
    builder.append(Ry, [1], -theta23)
    builder.append(CX, [1, 0])

    return builder.to_gate()

#PMNS that we built at Uniandes - Samuel Murillo, Prof. Andrés Flórez, Prof. Deywis Moreno, and Mauricio Guevara
#Here we use the original parameters of the model and we assumed delta_cp = 0 to reduce the number of gates
def PMNS_UniandesNoCP(theta12, theta23, theta13):
    builder = GateBuilder(2)
    
    builder.append(X, [1])
    builder.append(CX, [1, 0])
    builder.append(Ry, [0], theta12)
    builder.append(CX, [1, 0])
    builder.append(Ry, [0], -theta12)
    

    builder.append(CX, [0, 1])
    builder.append(X, [0])

    builder.append(Ry, [1], theta13)
    builder.append(CX, [0, 1])
    builder.append(Ry, [1], -theta13)
    
    builder.append(X, [0])
    builder.append(CX, [1, 0])

    builder.append(CX, [0, 1])
    builder.append(Ry, [1], theta23)
    builder.append(CX, [0, 1])
    builder.append(Ry, [1], -theta23)
    builder.append(CX, [1, 0])

    return builder.to_gate()

#Implementation of circuits in real hardware
#Sensitive data was censored
#Manual inputs are necessary at this time to obtain relevant information with the exception of probabilities and counts
def ThreeFlavourOscillation(
    initial_state_key,
    shots,
    LEnergies,
    m12, m23,
    PMNS,
    L=None,
    use_hardware=False,
    output_filename="oscillation_results.json"
):
    """
    Perform neutrino oscillation simulation on SpinQ hardware or simulator.

    Saves full data (probabilities, counts, fidelity, purity, hardware info)
    into a JSON file usable for later analysis.

    In hardware mode, fidelity and purity must be entered manually by the user.
    """

    # INITIAL STATE ENCODING
    initial_state = {
        "nu_e":  [0, 0],
        "nu_mu": [1, 0],
        "nu_tau": [0, 1]
    }

    if initial_state_key not in initial_state:
        raise ValueError("Unknown Initial State Key. Valid keys: nu_e, nu_mu, nu_tau")

    initial_state_value = initial_state[initial_state_key]

    # COMPILER + PMNS†
    comp = get_compiler("native")
    PMNS_dag = InverseBuilder(PMNS).to_gate()

    # BACKEND CONFIG
    if use_hardware:
        engine = get_nmr()
        config = NMRConfig()
        config.configure_ip("123.456.78.910") 
        config.configure_port(0000)
        config.configure_account("Name", "000000")
        config.configure_task("Name", "Name")
    else:
        engine = get_basic_simulator()
        config = BasicSimulatorConfig()

    config.configure_shots(shots)

    # Try to get hardware info
    try:
        hardware_info = engine.get_device_info()
    except:
        hardware_info = "Unavailable (simulator)"

    # MAIN RESULTS DICTIONARY
    results = {
        "metadata": {
            "initial_state": initial_state_key,
            "shots": shots,
            "m12": m12,
            "m23": m23,
            "L": L,
            "use_hardware": use_hardware,
            "timestamp": str(datetime.now()),
            "hardware_info": hardware_info
        },
        "data": {}
    }

    # MAIN LOOP
    for i in LEnergies:

        print(f"\n--- Running point L/E = {i} ---")

        # Phases
        if L is None:
            L_over_E = i
            tA = 2 * 1.27 * L_over_E * m23
            tB = 2 * 1.27 * L_over_E * m12
        else:
            E = i
            tA = 2 * 1.27 * (L/E) * m23
            tB = 2 * 1.27 * (L/E) * m12

        # Build circuit
        circ = Circuit()
        q = circ.allocateQubits(2)

        # Initial state
        if initial_state_value[0] == 1:
            circ << (X, q[0])
        if initial_state_value[1] == 1:
            circ << (X, q[1])

        # PMNS†
        circ << (PMNS_dag, [q[0], q[1]], [])

        # Evolution
        circ << (P, q[1], tA)
        circ << (P, q[0], tB)

        # PMNS
        circ << (PMNS, [q[0], q[1]], [])

        # Compile
        exe = comp.compile(circ, 2)

        # Unique task name for this point
        if use_hardware:
            config.configure_task(f"nuPMNS_{i:.4f}", "Name")

        # Run
        result = engine.execute(exe, config)

        # Extract basic data
        probabilities = result.probabilities
        counts = result.counts

        # MANUAL INPUT OF VALUES
        def ask_float(prompt):
            while True:
                x = input(prompt)
                try:
                    return float(x)
                except:
                    print("Invalid entry. You must enter a real number.")

        print("\nEnter the manual data obtained from the hardware:")

        fidelity = ask_float("  → Fidelidad (%): ")
        purity   = ask_float("  → Pureza (%): ")

        print(f"Registeded fidelity={fidelity}, purity={purity}")

        # Save
        results["data"][str(i)] = {
            "probabilities": probabilities,
            "counts": counts,
            "fidelity": fidelity,
            "purity": purity,
            "tA": float(tA),
            "tB": float(tB)
        }

        # Save progress after every iteration (safer)
        with open(output_filename, "w") as f:
            json.dump(results, f, indent=4)

        print(f"Data save in {output_filename}")

    print("\nSimulation completed.\n")
    return results

parameters = [7.42e-5, 2.51e-3, 2.51e-3, 33.45*np.pi/180, 42.1*np.pi/180, 8.62*np.pi/180]
m12, m23, m13, theta12, theta23, theta13 = parameters
LEnergies= np.linspace(0,1100,10)

# PMNS gate example
PMNS = PMNS_ArguellesJones()

results = ThreeFlavourOscillation(
    initial_state_key="nu_mu",
    shots=1024,
    LEnergies=LEnergies,
    m12=m12,
    m23=m23,
    PMNS=PMNS,
    L=None,                 # means sweep over L/E
    use_hardware=True,     # simulator for now
    output_filename="ArguellesJonesOptLvl2LE0to1100in10_nu_mu.json"
)