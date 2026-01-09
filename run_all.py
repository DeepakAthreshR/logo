import os
import subprocess
import sys

# --- CONFIGURATION ---
SCRIPTS_DIR = 'scripts'
DATA_DIR = 'data'
PROCESSED_DIR = 'processed_data'
RESULTS_DIR = 'results'

def run_pipeline():
    """
    Executes the scripts defined in the 'scripts' list sequentially.
    """
    # Scripts to run: (Filename, Step Number)
    # Note: Ensure these filenames match exactly what is in your scripts folder!
    scripts = [
        ('01_data_preprocessing.py', 1),
        ('06_custom_classifier.py', 2),
        ('05_evaluation.py', 3),         
    ]

    print(f"--- Starting Pipeline Execution ({len(scripts)} steps) ---")

    for script_name, step_num in scripts:
        script_path = os.path.join(SCRIPTS_DIR, script_name)
        
        # Check if file exists
        if not os.path.exists(script_path):
            print(f"\n[ERROR] Step {step_num}: File '{script_path}' not found.")
            print(f"Please rename your files in '{SCRIPTS_DIR}/' to match: {[s[0] for s in scripts]}")
            sys.exit(1)

        print(f"\n[STEP {step_num}] Running {script_name}...")
        
        try:
            # Run the script
            # We pass the current environment to ensure libraries are found
            result = subprocess.run([sys.executable, script_path], check=True)
            
            if result.returncode == 0:
                print(f"[SUCCESS] Step {step_num} completed.")
            else:
                print(f"[FAILURE] Step {step_num} failed with return code {result.returncode}.")
                sys.exit(result.returncode)
                
        except subprocess.CalledProcessError as e:
            print(f"\n[ERROR] Execution failed during {script_name}.")
            print(f"Error details: {e}")
            sys.exit(1)
        except Exception as e:
            print(f"\n[ERROR] An unexpected error occurred: {e}")
            sys.exit(1)

    print("\n" + "="*40)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("="*40)

if __name__ == "__main__":
    # 1. Setup Directories
    root_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(root_dir) # Ensure we are working from the project root
    
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(SCRIPTS_DIR, exist_ok=True)

    # 2. Start
    run_pipeline()