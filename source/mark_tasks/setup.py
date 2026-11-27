"""Installation script for the mark_tasks package"""

from setuptools import setup

setup(
    name="mark_tasks",
    version="0.1.0",
    description="Isaac Lab RL tasks for the Mark robot series",
    packages=[
        "mark_tasks",
        "mark_tasks.robots",
        "mark_tasks.tasks",
        "mark_tasks.tasks.locomotion",
        "mark_tasks.tasks.locomotion.mark_v1",
        "mark_tasks.tasks.locomotion.mark_v1.agents",
        "mark_tasks.tasks.locomotion.mark_v1.mdp",
        "mark_tasks.tasks.locomotion.mark_v2",
        "mark_tasks.tasks.locomotion.mark_v2.agents",
        "mark_tasks.tasks.locomotion.mark_v2.mdp",
        "mark_tasks.tasks.locomotion.mark_v3",
        "mark_tasks.tasks.locomotion.mark_v3.agents",
        "mark_tasks.tasks.locomotion.mark_v3.mdp",
    ],
    package_dir={"mark_tasks": "."},
    package_data={
        "mark_tasks.tasks.locomotion.mark_v1.agents": ["*.yaml"],
        "mark_tasks.tasks.locomotion.mark_v2.agents": ["*.yaml"],
        "mark_tasks.tasks.locomotion.mark_v3.agents": ["*.yaml"],
    },
    install_requires=["pyyaml"],
    python_requires=">=3.10",
    zip_safe=False,
)
