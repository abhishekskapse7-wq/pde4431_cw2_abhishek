# PDE4431 Coursework 2 – Shelf loading robot


🎥 **Demo video:** https://youtu.be/2LK4HeElMys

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
| 4 (P) | 0 | 0° | **d₄** = 0.28 + q₄ | 0 (fixed) | q₄ = 0 to 0.375 m |

This is the standard D-H convention: each row has constant aᵢ, αᵢ and dᵢ, and exactly one joint variable (in bold), with no offsets. Joints 1-3 are revolute, so θᵢ is the variable. Joint 4 is prismatic, so it has no θ variable: θ₄ stays at 0 and d₄ changes. The joint variable is the telescope extension q₄, and d₄ = 0.28 + q₄ is the total forearm length.

* d₁ = 0.45 m is the height of the shoulder above the floor.
* a₂ = 0.45 m is the length of the upper arm.
* α₁ = 90° turns the shoulder and elbow axes horizontal, so the arm swings in a vertical plane.
* α₃ = 90° makes z₃ point along the forearm. That means joint 4 slides the end effector along the forearm, like a telescope.
* With these frames, θ₃ = 90° means the arm is straight, and the forearm's angle to the horizontal is θ₂ + θ₃ − 90°.
* q₄ adds to the 0.28 m retracted forearm length.

The end effector position is the last column of ⁰T₄ = ⁰T₁ · ¹T₂ · ²T₃ · ³T₄.

## The task

* **Cubes:** three 6 cm cubes on the floor, 0.39 m from the base, behind the robot.
* **Bookcase:** one unit in front of the robot (front face at x = 0.76 m), with levels at 0.20 m, 0.45 m and 0.70 m.
* **Slots:** cube 1 goes to the low level on the left, cube 2 to the middle level in the centre, and cube 3 to the top level on the right.

Steps for each cube (J = joint motion, L = linear motion):
1. **MoveJ:** turn the base towards the cube.
2. **MoveJ:** go to a point 15 cm above the cube. The telescope is slid out only 0.12 m, and the shoulder and elbow bend to reach down, like a standard industrial arm.
3. **MoveL:** go straight down to the cube, grab it, then go straight back up. The telescope stays at 0.12 m and the shoulder and elbow make the straight line. At the cube the elbow is bent about 90°.
4. **MoveJ:** set the arm up for the shelf level, then turn the base to face the slot. The elbow stays bent upwards the whole time (θ₃ stays between −30° and 55°, well away from 90°, which would be straight), so the arm never flips or straightens out.
5. **MoveL:** slide into the shelf, lower the cube, let go, lift off and back out, all in straight lines.

At the end, a **MoveJ** takes the arm back to its home position.

## How it works (robot.py)

* **Forward kinematics:** `forward_kinematics(q)` multiplies the four D-H matrices.
* **Inverse kinematics:** `inverse_kinematics(x, y, z, angle)` solves the joints in closed form:
  * The base angle comes from atan2(y, x).
  * From the side, the elbow has to lie on the line back from the target along the forearm, and also 0.45 m from the shoulder. This gives a quadratic equation for the forearm length.
  * θ₂ comes from the elbow position. θ₃ = forearm angle − θ₂ + 90°, and q₄ = forearm length − 0.28 m.
  * For picking, `inverse_kinematics_fixed_telescope` holds q₄ at a set value. The forearm then has a fixed length, so the shoulder and elbow are solved like a normal two-link arm with the law of cosines.
  * For a typed target, `inverse_kinematics_any` tries a range of forearm angles and keeps the answer closest to where the robot already is.
* **Joint and linear motions:** the program uses the same two motion types as an industrial robot:
  * **MoveJ** (`move_j`): every joint goes from its start value to its end value at the same time. It's quick and simple, but the end effector follows a curve. It's used for the big moves in open space.
  * **MoveL** (`move_l`): the end effector goes in a straight line, with inverse kinematics solved at every frame. It's used near the cubes and inside the bookcase, where the path matters.
* **Smooth motion:** both kinds follow a quintic (5th-order) curve, s(u) = 10u³ − 15u⁴ + 6u⁵, so speed and acceleration start and finish at zero, with no jerks.
* **Speed limits:** each move's duration is worked out from joint speed limits (base 40°/s, shoulder 45°/s, elbow 60°/s, telescope 0.15 m/s, and 0.09 m/s for straight-line moves), so no joint moves faster than a real arm of this size would.

## Running it

```
pip install -r requirements.txt
python simulation.py
```

The window has the 3D view on the left and four sections on the right.

* **Simulation:** **Pick 1 / Pick 2 / Pick 3** animate one cube going to its shelf, and **Run All** does all three. **Pause** stops the motion and changes to **Resume**. **Reset** puts the cubes back, sends the robot home and clears the path. The green line underneath says what the robot is doing.
* **Forward Kinematics:** one slider per joint (θ₁, θ₂, θ₃ in degrees, q₄ in metres), limited to the joint ranges. Moving a slider updates the robot, the D-H table and the tool position, which is read from the last column of ⁰T₄. The sliders also follow the robot during the animation.
* **Inverse Kinematics:** type X, Y and Z in metres and press **Move to Target** (or Enter). The robot solves the joints, checks the limits and moves there with a joint motion. A red cross marks the target, and the error between the target and the actual end effector position (from forward kinematics) is shown in mm. If the point can't be reached, it says so and the robot doesn't move.
* **Standard DH Parameters:** the live D-H table. The joint variables (θ₁, θ₂, θ₃ and d₄) are in blue.
* **Path colours:** the end-effector path is drawn as grey dashes for MoveJ and solid green for MoveL. It is cleared at the start of each pick.
* **Workspace:** shows a wireframe of the boundary the end effector can reach. It is found by sweeping the joints through their ranges, so it is an approximation. It also shows the hole around the shoulder that the end effector can't reach, because the forearm can't get shorter than 0.28 m and the elbow can't fold back fully.
* **Coordinate Frames:** shows the D-H frames at each joint (x red, y green, z blue). Frames 2 and 3 share an origin, so they have one label.
* **Joint Graphs:** opens a window with each joint plotted against time for the last run. The green bands mark the MoveL parts.

Tests: `pytest`

## Extra features

* An animated pick-and-place for all three cubes
* Closed-form inverse kinematics, with the answer checked using forward kinematics
* Joint (MoveJ) and linear (MoveL) motions, as on a real industrial robot, all with smooth quintic timing
* Picking with a short telescope and a bent elbow, like a standard industrial arm
* Move times based on joint speed limits
* Pause / Resume, a live D-H table, and joint sliders that follow the animation
* Inverse kinematics to a typed target, with the position error shown in mm
* Joint graphs, a workspace boundary wireframe and the D-H coordinate frames
* The Jacobian and a manipulability value, which shows how freely the arm can move and drops to 0 at a singularity
* Smooth animation: only the moving parts are redrawn each frame (blitting), and the motion is blended between planned frames, so it plays at the screen's full frame rate
* Automated tests

## Files

```
robot.py        D-H table, forward/inverse kinematics, path planning, Jacobian
simulation.py   matplotlib stick-diagram simulation with controls
test_robot.py   tests
```
