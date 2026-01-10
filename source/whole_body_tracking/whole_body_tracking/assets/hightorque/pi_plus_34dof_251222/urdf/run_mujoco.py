import time
import mujoco
import mujoco.viewer
import os

def main():
    # Use absolute path to the XML file
    xml_path = "/home/sunteng/Mini-Pi-Plus_BeyondMimic-master/source/whole_body_tracking/whole_body_tracking/assets/hightorque/pi_plus_34dof_251222/urdf/lion.xml"
    
    # Check if file exists
    if not os.path.exists(xml_path):
        print(f"Error: Could not find model file at {xml_path}")
        return

    print(f"Loading model from {xml_path}...")
    
    try:
        # Load the model and data
        m = mujoco.MjModel.from_xml_path(xml_path)
        d = mujoco.MjData(m)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    print("Model loaded successfully.")
    print("Launching viewer...")
    print("Press Space to pause/resume, Backspace to reset.")

    # Launch the passive viewer
    with mujoco.viewer.launch_passive(m, d) as viewer:
        start_time = time.time()
        
        # Simulation loop
        while viewer.is_running():
            step_start = time.time()

            # Advance the simulation
            mujoco.mj_step(m, d)

            # Sync the viewer with the simulation state
            viewer.sync()

            # Try to run in real-time
            time_until_next_step = m.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

if __name__ == "__main__":
    main()
