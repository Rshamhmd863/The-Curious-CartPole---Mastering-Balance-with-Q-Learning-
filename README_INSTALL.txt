CARTPOLE INTERACTIVE STUDIO — FIXED START BUILD
================================================

Extract these files into the existing CartPole_DQN_Project folder, replacing
only interactive_studio.py and interactive_studio.html.

Run in PowerShell:

  Set-Location "C:\Users\Osama\OneDrive\Desktop\CartPole_DQN_Project"
  & ".\.venv\Scripts\python.exe" ".\interactive_studio.py"

Keep the PowerShell window open. Browser: http://127.0.0.1:8765
Stop with Ctrl+C.

Start now explicitly starts the physics ticker. If an episode has already ended,
Start automatically resets it before continuing. Ticker errors are caught and
printed in PowerShell rather than silently killing the simulation.

The AI mode requires models/cartpole_dqn.pth and a compatible dqn_model.py.
