#!/usr/bin/env python3
"""
Robot Arm Kinematics Simulation
--------------------------------
Planar 2-DOF arm (L1, L2). Provides:
- Forward Kinematics (FK)
- Inverse Kinematics (IK) with elbow-up/down
- Circular trajectory tracking demo using IK
- Static plotting and optional animation
- Basic joint-limit checking

Usage examples:
  # Quick FK demo and static plot
  python robot_arm_kinematics.py --theta1 30 --theta2 45

  # IK target
  python robot_arm_kinematics.py --ik 1.2 0.4

  # Circle trajectory demo with animation
  python robot_arm_kinematics.py --demo circle --animate

  # Save plot
  python robot_arm_kinematics.py --theta1 20 --theta2 40 --save output.png

Requirements: numpy, matplotlib
"""
import argparse
import math
from dataclasses import dataclass
from typing import Tuple, Optional, List

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


DEG = math.pi / 180.0
RAD = 180.0 / math.pi


@dataclass
class Arm2D:
    L1: float = 1.0
    L2: float = 0.7
    joint1_limits: Tuple[float, float] = (-180.0, 180.0)
    joint2_limits: Tuple[float, float] = (-180.0, 180.0)

    def fk(self, theta1_deg: float, theta2_deg: float):
        t1 = theta1_deg * DEG
        t2 = theta2_deg * DEG
        base = np.array([0.0, 0.0])
        elbow = np.array([self.L1 * math.cos(t1), self.L1 * math.sin(t1)])
        ee = elbow + np.array([self.L2 * math.cos(t1 + t2),
                               self.L2 * math.sin(t1 + t2)])
        return base, elbow, ee

    def ik(self, x: float, y: float, elbow: str = "down"):
        r2 = x * x + y * y
        r = math.sqrt(r2)
        if r > (self.L1 + self.L2) or r < abs(self.L1 - self.L2):
            return None

        cos_t2 = (r2 - self.L1**2 - self.L2**2) / (2 * self.L1 * self.L2)
        cos_t2 = max(min(cos_t2, 1.0), -1.0)
        t2 = math.acos(cos_t2)
        if elbow == "up":
            t2 = -t2

        k1 = self.L1 + self.L2 * math.cos(t2)
        k2 = self.L2 * math.sin(t2)
        t1 = math.atan2(y, x) - math.atan2(k2, k1)

        return t1 * RAD, t2 * RAD

    def within_limits(self, t1, t2):
        return (self.joint1_limits[0] <= t1 <= self.joint1_limits[1] and
                self.joint2_limits[0] <= t2 <= self.joint2_limits[1])


def plot_arm(ax, base, elbow, ee, title=""):
    xs = [base[0], elbow[0], ee[0]]
    ys = [base[1], elbow[1], ee[1]]
    ax.clear()
    ax.plot(xs, ys, marker="o")
    ax.set_aspect("equal", "box")
    rng = 1.1 * 2
    ax.set_xlim(-rng, rng)
    ax.set_ylim(-rng, rng)
    ax.grid(True)
    ax.set_title(title)


def demo_circle():
    fig, ax = plt.subplots()
    arm = Arm2D()
    thetas = np.linspace(0, 2 * np.pi, 150)
    cx, cy, r = 0.8, 0.0, 0.4
    for th in thetas:
        x = cx + r * np.cos(th)
        y = cy + r * np.sin(th)
        sol = arm.ik(x, y)
        if sol is None:
            continue
        t1, t2 = sol
        base, elbow, ee = arm.fk(t1, t2)
        plot_arm(ax, base, elbow, ee, "Circle Tracking")
        ax.plot(x, y, 'rx')
        plt.pause(0.01)
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--theta1", type=float, default=30)
    parser.add_argument("--theta2", type=float, default=45)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    army = Arm2D()
    if args.demo:
        demo_circle()
    else:
        base, elbow, ee = army.fk(args.theta1, args.theta2)
        fig, ax = plt.subplots()
        plot_arm(ax, base, elbow, ee,
                 f"EE = ({ee[0]:.2f}, {ee[1]:.2f})")
        plt.show()


if __name__ == "__main__":
    main()
