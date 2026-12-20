from setuptools import find_packages, setup
from pathlib import Path

package_name = 'mpc'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    package_data={
        'mpc': [
            'config/*.yaml',
            'urdf/*.urdf',
        ],
    },
    include_package_data=True,
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=[
        'setuptools',
        'numpy',
        'scipy',
        'osqp',
        'pyyaml',
    ],
    zip_safe=True,
    maintainer='iconlab',
    maintainer_email='dayiethan@gmail.com',
    description='Time-to-go Cartesian MPC and task-priority IK for Kinova Gen3 ball catching.',
    license='BSD-3-Clause',
    entry_points={
        'console_scripts': [
            'mpc_node = mpc.mpc_node:main',
        ],
    },
)
