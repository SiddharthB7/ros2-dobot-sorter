from setuptools import find_packages, setup

package_name = 'dobot_sorter'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='siddharth',
    maintainer_email='siddharth@todo.todo',
    description='ROS 2 Dobot Magician Lite color block sorter with service control',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
    'console_scripts': [
        'block_sorter = dobot_sorter.block_sorter_node:main',
        'calibration = dobot_sorter.calibration:main',
    ],
}
)
