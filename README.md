# PDE4431 Coursework 2 – Shelf loading robot

**Author:** Abhishek · **Language:** Python (numpy + matplotlib)

🎥 **Demo video:** 

A 4-joint robot arm that picks three cubes up from the floor and puts each one on a different level of a bookcase. The robot is defined by its D-H parameters and shown as a stick diagram in an animated 3D simulation.

![Simulation window](screenshot.png)

## The robot

The arm has 4 joints. Three are revolute and one is prismatic (R-R-R-P):

| Joint | Type | What it does |
|---|---|---|
| 1 | Revolute | turns the whole arm around the vertical axis |
| 2 | Revolute | shoulder: raises and lowers the upper arm |
| 3 | Revolute | elbow: sets the angle of the forearm |
| 4 | Prismatic | telescopic forearm: slides the end effector in and out |

In the stick diagram the blue lines are the links, the circles are the revolute joints, the orange square is the prismatic joint and the orange line is how far the telescope has slid out.

## D-H parameters

Standard convention, Tᵢ = Rz(θᵢ) · Tz(dᵢ) · Tx(aᵢ) · Rx(αᵢ):

| Joint (i) | aᵢ (m) | αᵢ | dᵢ (m) | θᵢ | Range |
|---|---|---|---|---|---|
| 1 (R) | 0 | 90° | 0.45 | **θ₁** | −170° to 170° |
| 2 (R) | 0.45 | 0° | 0 | **θ₂** | −45° to 110° |
| 3 (R) | 0 | 90° | 0 | **θ₃** | −60° to 180° |
| 4 (P) | 0 | 0° | 0.28 + **d₄** | 0 (fixed) | d₄ = 0 to 0.375 m |

This is the standard D-H convention: each row has constant aᵢ, αᵢ and dᵢ, and exactly one joint variable (in bold), with no offsets. Joints 1-3 are revolute, so θᵢ is the variable. Joint 4 is prismatic, so it has no θ variable: θ₄ stays at 0 and d₄ changes.

* d₁ = 0.45 m is the height of the shoulder above the floor.
* a₂ = 0.45 m is the length of the upper arm.
* α₁ = 90° turns the shoulder and elbow axes horizontal, so the arm swings in a vertical plane.
* α₃ = 90° makes z₃ point along the forearm. That means joint 4 slides the end effector along the forearm, like a telescope.
* With these frames, θ₃ = 90° means the arm is straight, and the forearm's angle to the horizontal is θ₂ + θ₃ − 90°.
* d₄ adds to the 0.28 m retracted forearm length.

The end effector position is the last column of ⁰T₄ = ⁰T₁ · ¹T₂ · ²T₃ · ³T₄.

## The task

* **Cubes:** three 6 cm cubes on the floor, 0.39 m from the base, behind the robot.
* **Bookcase:** one unit in front of the robot (front face at x = 0.76 m), with levels at 0.20 m, 0.45 m and 0.70 m.
* **Slots:** cube 1 goes to the low level on the left, cube 2 to the middle level in the centre, and cube 3 to the top level on the right.

Steps for each cube (J = joint motion, L = linear motion):
1. **MoveJ:** turn the base towards the cube.
2. **MoveJ:** go to a point 15 cm above the cube, with the forearm pointing straight down.
3. **MoveL:** go straight down to the cube, grab it, then go straight back up. Because the forearm is vertical, only the telescope (joint 4) moves.
4. **MoveJ:** set the arm up for the shelf level, then turn the base to face the slot. The elbow stays bent upwards the whole time (θ₃ stays between −30° and 55°, well away from 90°, which would be straight), so the arm never flips or straightens out, just like a normal industrial arm.
5. **MoveL:** slide into the shelf, lower the cube, let go, lift off and back out, all in straight lines.

At the end, a **MoveJ** takes the arm back to its home position.

## How it works (robot.py)

* **Forward kinematics:** `forward_kinematics(q)` multiplies the four D-H matrices.
* **Inverse kinematics:** `inverse_kinematics(x, y, z, angle)` solves the joints in closed form:
  * The base angle comes from atan2(y, x).
  * From the side, the elbow has to lie on the line back from the target along the forearm, and also 0.45 m from the shoulder. This gives a quadratic equation for the forearm length.
  * θ₂ comes from the elbow position. θ₃ = forearm angle − θ₂ + 90°, and d₄ = forearm length − 0.28 m.
* **Joint and linear motions:** the program uses the same two motion types as an industrial robot:
  * **MoveJ** (`move_j`): every joint goes from its start value to its end value at the same time. It's quick and simple, but the end effector follows a curve. It's used for the big moves in open space.
  * **MoveL** (`move_l`): the end effector goes in a straight line, with inverse kinematics solved at every frame. It's used near the cubes and inside the bookcase, where the path matters.
* **Smooth motion:** both kinds follow a quintic (5th-order) curve, so speed and acceleration start and finish at zero, with no jerks.

## Running it

```
pip install -r requirements.txt
python simulation.py
```

* **Pick 1 / Pick 2 / Pick 3:** animate one cube going to its shelf. **Run all** does all three.
* **Sliders:** move each joint yourself (forward kinematics). The D-H table and the end effector position update live.
* **x, y, z + MoveJ / MoveL:** type a point and the robot moves its end effector there (inverse kinematics), with either a joint motion or a straight line. Try both to the same point to see the difference. The answer is checked with forward kinematics, and the error is shown.
* **Path colours:** the end-effector path is drawn as grey dashes for MoveJ and solid green for MoveL. The step shown under the buttons also says which motion is running.
* **Joint graphs:** plots how each joint moved during the last run. The green bands mark the MoveL parts.
* **Workspace:** shows dots for the points the end effector can reach.
* **Reset:** puts the cubes back and the robot home.

Tests: `pytest`

## Extra features

* An animated pick-and-place for all three cubes
* Closed-form inverse kinematics, with the answer checked using forward kinematics
* Joint (MoveJ) and linear (MoveL) motions, as on a real industrial robot, all with smooth quintic timing
* Telescope-only lifting: only the prismatic joint moves when picking a cube up
* Joint graphs and a workspace plot
* The Jacobian and a manipulability value, which shows how freely the arm can move and drops to 0 at a singularity
* Smooth animation: only the moving parts are redrawn each frame (blitting), and the motion is blended between planned frames, so it plays at the screen's full frame rate
* Automated tests

## Files

```
robot.py        D-H table, forward/inverse kinematics, path planning, Jacobian
simulation.py   matplotlib stick-diagram simulation with controls
test_robot.py   tests
```
