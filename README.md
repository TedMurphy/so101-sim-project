This was the SO101 robotic arm R2S2R project I started 3/3/26.  Ended 12/10/26

- set up the SO101 arm
- created REAL episodes
- selected ACT as the policy after trying as many HF policies as worked at that time
- the ACT REAL policy worked fine on the trained actions
- simulated the REAL actions in Isaac Lab using the script replay_episodes
- set up the camera, the mat, the robot, the cylinder and the cup in SIM
- in the end, the sticking point was the robot arm - the arm in SIM did not match the arm in REAL sufficiently
- so, the REAL policy did not work in SIM.
- saved the replayed SIM episodes as a new dataset over at HF
- created an ACT policy on those SIM episodes.
- that policy worked fine in SIM on Isaac Lab
- running the SIM policy in REAL, however, failed.  Close, but failed pick and place.
- presumably the cause of the failure of the REAL policy in SIM was the same as caused the failure of the SIM policy in REAL
- also developed a means of extending the SIM policies in SIM.  Very nice, and worked in SIM.  But did not help in REAL
- https://huggingface.co/Screener2 for datasets and policies in this project
- moving away from policies towards using an llm and skills to move the robot.
- check out run_agent_in_sim.py and run_agent_in_real.py
- failure in using home brewed ik makes me think I should switch to a MoveIt stack.  maybe qwen as well.
