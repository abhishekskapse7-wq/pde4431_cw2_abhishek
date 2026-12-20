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
| 3 (R) | 0 | 90° | 0 | **θ₃** + 90° | −150° to 150° |
| 4 (P) | 0 | 0° | 0.28 + **d₄** | 0 (fixed) | d₄ = 0 to 0.375 m |

The joint variables are in bold. Joint 4 is prismatic, so it has no θ variable: θ₄ stays at 0 and d₄ changes.

* d₁ = 0.45 m is the height of the shoulder above the floor.
* a₂ = 0.45 m is the length of the upper arm.
* α₁ = 90° turns the shoulder and elbow axes horizontal, so the arm swings in a vertical plane.
* The +90° offset on θ₃ together with α₃ = 90° makes z₃ point along the forearm. That means joint 4 slides the end effector along the forearm, like a telescope.
* d₄ adds to the 0.28 m retracted forearm length.

The end effector position is the last column of ⁰T₄ = ⁰T₁ · ¹T₂ · ²T₃ · ³T₄.

## The task

* **Cubes:** three 6 cm cubes on the floor, 0.39 m from the base, behind the robot.
* **Bookcase:** one unit in front of the robot (front face at x = 0.76 m), with levels at 0.20 m, 0.45 m and 0.70 m.
* **Slots:** cube 1 goes to the low level on the left, cube 2 to the middle level in the centre, and cube 3 to the top level on the right.

Steps for each cube:
1. Turn the base towards the cube.
2. Move above it with the forearm pointing straight down.
3. Extend the telescope down to the cube, grab it, and pull the telescope back in to lift it. Only joint 4 moves for this.
4. Set the arm up for the shelf level, then turn the base to face the slot. The elbow stays bent upwards the whole time (between 35° and 120°), so the arm never flips or straightens out, just like a normal industrial arm.
5. Slide into the shelf in a straight line, lower the cube, let go, lift off and back out.

At the end, the arm goes back to its home position.

## How it works (robot.py)

* **Forward kinematics:** `forward_kinematics(q)` multiplies the four D-H matrices.
* **Inverse kinematics:** `inverse_kinematics(x, y, z, angle)` solves the joints in closed form:
  * The base angle comes from atan2(y, x).
  * From the side, the elbow has to lie on the line back from the target along the forearm, and also 0.45 m from the shoulder. This gives a quadratic equation for the forearm length.
  * θ₂, θ₃ and d₄ follow from that length.
* **Smooth motion:** every move follows a quintic (5th-order) curve, so speed and acceleration start and finish at zero, with no jerks.
* **Straight lines:** for the moves into and out of the shelf, inverse kinematics is solved at every frame, so the end effector travels in a straight line.

## Running it

```
pip install -r requirements.txt
python simulation.py
```

* **Pick 1 / Pick 2 / Pick 3:** animate one cube going to its shelf. **Run all** does all three.
* **Sliders:** move each joint yourself (forward kinematics). The D-H table and the end effector position update live.
* **x, y, z + Go:** type a point and the robot moves its end effector there (inverse kinematics). The answer is checked with forward kinematics, and the error is shown.
* **Joint graphs:** plots how each joint moved during the last run.
* **Workspace:** shows dots for the points the end effector can reach.
* **Reset:** puts the cubes back and the robot home.

Tests: `pytest`

## Extra features

* An animated pick-and-place for all three cubes
* Closed-form inverse kinematics, with the answer checked using forward kinematics
* Smooth quintic motion, plus straight-line moves into the shelves
* Telescope-only lifting: only the prismatic joint moves when picking a cube up
* Joint graphs and a workspace plot
* The Jacobian and a manipulability value, which shows how freely the arm can move and drops to 0 at a singularity
* Automated tests

## Files

```
robot.py        D-H table, forward/inverse kinematics, path planning, Jacobian
simulation.py   matplotlib stick-diagram simulation with controls
test_robot.py   tests
```
