from setuptools import setup, find_packages
import os
from glob import glob

package_name = 'kinova_rl'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    package_data={
        'kinova_rl': ['assets/*.xml'],
    },
    include_package_data=True,
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=[
        'setuptools',
        'gymnasium>=0.29.0',
        'stable-baselines3>=2.0.0',
        'mujoco>=3.0.0',
        'numpy>=1.24.0',
    ],
    zip_safe=True,
    maintainer='Your Name',
    maintainer_email='your.email@example.com',
    description='RL package for Kinova ball catching',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'train_kinova_rl = kinova_rl.train:main',
            'test_kinova_rl = kinova_rl.test_model:main',
            'render_kinova_rl = kinova_rl.render_model:main',
            'render_ball_throw = kinova_rl.render_ball_throw:main',
            'rl_control_node = kinova_rl.rl_control_node:main',
        ],
    },
)

