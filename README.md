# Shelf Loader: a 4-joint R-R-R-P manipulator (PDE4431 Coursework 2)

**Module:** PDE4431 Robot Manipulation · **Language:** Python (matplotlib) · **Author:** Abhishek

🎥 **Demo video:** 

This project models a 4-joint robot arm and simulates it in Python. The arm picks three cubes up from the floor and places them in a three-level bookcase. Each cube goes to its own slot, and each slot is on a different level and at a different position. The robot is defined by its Denavit-Hartenberg parameters, and it is drawn as a line model in a 3D matplotlib window.

![Simulator window](docs/screenshot.png)

![Joint graphs](docs/joint_graphs.png)

![Workspace dome](docs/workspace_dome.png)

---

## 1. Robot design

The arm has four joints. The last one is prismatic.

| Joint | Type | Function |
|---|---|---|
| J1 Base yaw | Revolute | Turns the arm about the vertical axis |
| J2 Shoulder pitch | Revolute | Raises and lowers the upper arm |
| J3 Elbow pitch | Revolute | Sets the angle of the forearm |
| J4 Telescopic forearm | **Prismatic** | Extends the forearm along its own axis |

The prismatic joint is a telescopic forearm. It slides the end effector along the forearm, from 0.32 m to 0.695 m from the elbow, a stroke of 0.375 m. When the forearm points straight down, the telescope on its own lowers the end effector onto a cube and lifts it again.

### D-H parameters (standard convention: Tᵢ = Rz(θᵢ)·Tz(dᵢ)·Tx(aᵢ)·Rx(αᵢ))

| Axis (i) | aᵢ (m) | αᵢ | dᵢ (m) | θᵢ | Joint variable range |
|---|---|---|---|---|---|
| 1 (R) | 0 | 90° | 0.65 | **θ₁** | −170° … 170° |
| 2 (R) | 0.40 | 0° | 0 | **θ₂** | −45° … 110° |
| 3 (R) | 0 | 90° | 0 | **θ₃** + 90° | −150° … 150° |
| 4 (P) | 0 | 0° | 0.32 + **d₄** | 0° | d₄ = 0 … 0.375 m |

⁰T₄ = ⁰T₁ · ¹T₂ · ²T₃ · ³T₄

* **Coordinate frame:** the origin is at the base on the floor. Z points up, and +X points towards the bookcase.
* **α₁ = 90°** turns the shoulder and elbow axes horizontal, so the arm moves in a vertical plane that the base turns.
* **θ₃ has a +90° offset, and α₃ = 90°.** Together they point z₃ along the forearm, so joint 4 slides the end effector straight along the forearm.
* **Joint 4 is translational, so it has no θ variable.** θ₄ is fixed at 0°, and its joint variable is d₄, the extension.
* **Variables and constants:** for joints 1-3 the variable is θᵢ and dᵢ is constant. For joint 4 the variable is d₄ and θ₄ is constant.
* **Approach angle:** the forearm angle from horizontal is θ₂ + θ₃. It is −90° (straight down) for picking from the floor. For each shelf slot, the program chooses the angle with the most clearance: −18°, −34° and −16° for slots 1, 2 and 3.

## 2. Scene

| Item | Position |
|---|---|
| Bookcase | One unit 0.92 m wide and 0.30 m deep. Its front face is 0.76 m in front of the robot. It has three levels, with top surfaces at **0.20 m, 0.45 m and 0.70 m**. |
| Slot 1 | Level 1, left: (0.86, 0.24, 0.20) |
| Slot 2 | Level 2, centre: (0.86, 0.00, 0.45) |
| Slot 3 | Level 3, right: (0.86, −0.24, 0.70) |
| Cubes 1-3 | 6 cm cubes on the floor, 0.39 m from the base at 125°, 165° and −150° (behind the robot) |

## 3. Running the simulator

```bash
pip install -r requirements.txt
python sim.py
```

### Controls
* **Pick 1 & Place / Pick 2 & Place / Pick 3 & Place:** animates the full sequence for that cube. **Run all three** does the whole task. **Pause**, **Home**, **Reset** and **Speed** control playback.
* **Joint sliders (forward kinematics):** θ₁, θ₂, θ₃ and the telescopic extension d₄. The end effector, the D-H table and ⁰T₄ update as you move them.
* **Move the end effector (inverse kinematics):** type X, Y, Z and press **Go**, or jog the end effector with the arrow keys (X/Y) and Page Up/Page Down (Z). The program solves the joint values.
* **Grab cube / Release cube:** pick a cube up by hand when the end effector is on it.
* **View options:** joint frames (the x, y and z axes of each D-H frame), the end-effector path, the **workspace dome** (a see-through envelope of every point the end effector can reach) and **orbit view** (the camera circles the cell, even during an animation).
* **Live D-H table** in the Axis | aᵢ | αᵢ | dᵢ | θᵢ layout, with the joint variables highlighted in blue (θ₄ shows as fixed), and the **⁰T₄** matrix.
* **Joint graphs:** opens a window with the position and velocity of every joint during the last animated task.
* **Readouts:** the end-effector position, approach angle, manipulability (with a near-singularity warning), the tightest clearance, and an FK check of every IK solution.

To render the full task to a video file instead (this needs ffmpeg):

```bash
python sim.py --record
```

## 4. How it works

### Forward kinematics
`fk_all(q)` multiplies the four D-H transforms in order to get every frame, from ⁰T₁ to ⁰T₄. The end-effector position is the last column of ⁰T₄.

### Inverse kinematics
* **With a set approach angle φ (used for planned motion):** θ₁ = atan2(y, x). The elbow must lie on the line back from the target along φ, and also on the circle of radius a₂ around the shoulder. Together these give a quadratic in the forearm length d. Then θ₂ = atan2 of the elbow position, θ₃ = φ − θ₂, and d₄ = d − 0.32.
* **Position only (used for typing a target or jogging):** the arm has four joints for three coordinates. The telescope keeps its current length if it can, and the shoulder and elbow are found as a two-link planar problem. If the target can't be reached at that length, the nearest telescope length that gives a valid, collision-free pose is used.

### Trajectory planning
Every move uses a **quintic (5th-order) time profile**, so position, velocity and acceleration are all zero at the start and end of each move. Move durations come from the joint speed limits. For one cube, the steps are:
1. Turn the base towards the cube (only the base joint moves).
2. Move above the cube with the forearm pointing straight down.
3. Extend the telescope down to the cube, grab it, and retract the telescope to lift it. **Only the prismatic joint moves.**
4. Set the arm for the target level while still behind the robot, then turn **only the base** to face the slot.
5. Slide into the level in a straight line, lower the cube onto the shelf, release it, rise and withdraw.
6. After the last cube, return to the home pose.

### Collision checking
Every pose of every planned motion is checked against the bookcase, the floor, the other cubes and the robot's own base. The links are treated as capsules (line segments with a radius), and the obstacles as boxes. The arm must keep at least 20 mm of clearance; the end effector and the carried cube must keep 5 mm. The planner refuses any motion that breaks these rules, and joint sliders or IK targets that would cause a collision are blocked.

### Jacobian, manipulability and singularities
`jacobian(q)` builds the 3 × 4 linear-velocity Jacobian from the D-H frames:
* a revolute joint gives the column zᵢ₋₁ × (pₑ − pᵢ₋₁)
* the prismatic joint gives the column zᵢ₋₁

`manipulability(q)` returns Yoshikawa's measure, w = √det(J Jᵀ). It drops to zero at a singularity.

Because of the telescope, a straight elbow is **not** a singularity for this arm: the prismatic joint can still move the end effector along the forearm. The singular case is when the end effector lies on the base axis, where turning the base no longer moves it. The simulator shows w live and warns when it falls below 0.02.

## 5. Advanced features (independent study)
Beyond forward and inverse kinematics, the project includes:
1. **Animated pick-and-place** of all three cubes, with pause, speed control and video export.
2. **Closed-form IK for an R-R-P chain with a chosen approach angle** (a quadratic in the telescope length), plus position-only IK that resolves the redundancy of four joints for three coordinates.
3. **Quintic trajectory planning**, timed from joint speed limits, with straight-line Cartesian moves into and out of the bookcase.
4. **Telescope-only vertical moves:** picking from the floor moves only the prismatic joint.
5. **The Jacobian, the manipulability index and singularity detection.**
6. **Collision and self-collision checking** on every planned frame, with unsafe manual moves blocked.
7. **Joint position and velocity graphs**, showing the smooth start and stop of each move and the telescope-only moves.
8. **A workspace dome**, as robot simulation software shows it: the arm plane is swept through every joint value, and the outer reach boundary is turned about the base axis. The gap behind the robot is the ±170° base limit. Also: the D-H joint frames in 3D and an orbiting camera.
9. **Automated tests** (`pytest`).

### Results
* All four required positions (the floor and the three slots) are reached exactly.
* The full three-cube task takes about 93 s at 1× speed. The arm never comes closer than 20 mm to anything, and every joint stays within its limits.

## 6. Tests

```bash
pytest -q
```

The tests check:
* FK against hand-calculated poses
* that the D-H table reproduces FK
* the telescope geometry
* IK round trips
* that unreachable targets are rejected
* that picking from the floor uses only the prismatic joint
* the Jacobian against numerical differentiation
* singularity detection
* a collision-free full task in all six pick orders

## 7. Files

```
robot.py            Kinematics engine: D-H model, FK, IK, trajectory planning, collision checking
sim.py              Interactive matplotlib simulator (and --record for video)
tests/test_robot.py Automated checks
requirements.txt    matplotlib, numpy, pytest
```
