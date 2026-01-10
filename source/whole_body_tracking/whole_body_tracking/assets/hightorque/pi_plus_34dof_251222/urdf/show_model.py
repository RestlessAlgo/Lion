import mujoco
import mujoco.viewer
import os

def main():
    # Use absolute path to the XML file
    xml_path = "/home/sunteng/Mini-Pi-Plus_BeyondMimic-master/source/whole_body_tracking/whole_body_tracking/assets/hightorque/pi_plus_34dof_251222/urdf/lion.xml"
    
    if not os.path.exists(xml_path):
        print(f"Error: File not found at {xml_path}")
        return

    # Load model and data
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)

    print(f"Displaying {xml_path}...")
    print("Close the window to exit.")

    # Launch the viewer (blocking call - handles the loop internally)
    mujoco.viewer.launch(m, d)

if __name__ == "__main__":
    main()
