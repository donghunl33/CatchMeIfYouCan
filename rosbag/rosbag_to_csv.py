#!/usr/bin/env python3
"""
Convert ROS2 bag files to CSV format.
Usage: python3 rosbag_to_csv.py <bag_folder>
Example: python3 rosbag_to_csv.py ball_catch_20241209_143000
"""

import sys
import os
import csv
from pathlib import Path

from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

# Message type imports
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64


def get_message_type(type_name: str):
    """Get message class from type name string."""
    return get_message(type_name)


def pose_stamped_to_row(msg, timestamp_ns):
    """Convert PoseStamped to CSV row."""
    return {
        'timestamp_ns': timestamp_ns,
        'timestamp_s': timestamp_ns / 1e9,
        'frame_id': msg.header.frame_id,
        'pos_x': msg.pose.position.x,
        'pos_y': msg.pose.position.y,
        'pos_z': msg.pose.position.z,
        'ori_x': msg.pose.orientation.x,
        'ori_y': msg.pose.orientation.y,
        'ori_z': msg.pose.orientation.z,
        'ori_w': msg.pose.orientation.w,
    }


def twist_stamped_to_row(msg, timestamp_ns):
    """Convert TwistStamped to CSV row."""
    return {
        'timestamp_ns': timestamp_ns,
        'timestamp_s': timestamp_ns / 1e9,
        'frame_id': msg.header.frame_id,
        'linear_x': msg.twist.linear.x,
        'linear_y': msg.twist.linear.y,
        'linear_z': msg.twist.linear.z,
        'angular_x': msg.twist.angular.x,
        'angular_y': msg.twist.angular.y,
        'angular_z': msg.twist.angular.z,
    }


def joint_state_to_row(msg, timestamp_ns):
    """Convert JointState to CSV row."""
    row = {
        'timestamp_ns': timestamp_ns,
        'timestamp_s': timestamp_ns / 1e9,
    }
    # Add each joint's position, velocity, effort
    for i, name in enumerate(msg.name):
        safe_name = name.replace('/', '_')
        if i < len(msg.position):
            row[f'{safe_name}_pos'] = msg.position[i]
        if i < len(msg.velocity):
            row[f'{safe_name}_vel'] = msg.velocity[i]
        if i < len(msg.effort):
            row[f'{safe_name}_effort'] = msg.effort[i]
    return row


def float64_to_row(msg, timestamp_ns):
    """Convert Float64 to CSV row."""
    return {
        'timestamp_ns': timestamp_ns,
        'timestamp_s': timestamp_ns / 1e9,
        'data': msg.data,
    }


def generic_to_row(msg, timestamp_ns):
    """Generic converter - just stores timestamp and string representation."""
    return {
        'timestamp_ns': timestamp_ns,
        'timestamp_s': timestamp_ns / 1e9,
        'data': str(msg),
    }


def convert_bag_to_csv(bag_path: str, output_dir: str = None):
    """Convert a ROS2 bag to CSV files (one per topic)."""
    
    bag_path = Path(bag_path)
    if not bag_path.exists():
        print(f"Error: Bag path '{bag_path}' does not exist")
        return
    
    # Output directory
    if output_dir is None:
        output_dir = bag_path.parent / f"{bag_path.name}_csv"
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Converting: {bag_path}")
    print(f"Output to:  {output_dir}")
    
    # Setup reader
    storage_options = StorageOptions(uri=str(bag_path), storage_id='sqlite3')
    converter_options = ConverterOptions(
        input_serialization_format='cdr',
        output_serialization_format='cdr'
    )
    
    reader = SequentialReader()
    reader.open(storage_options, converter_options)
    
    # Get topic info
    topic_types = {info.name: info.type for info in reader.get_all_topics_and_types()}
    print(f"\nTopics found: {len(topic_types)}")
    for topic, msg_type in topic_types.items():
        print(f"  {topic} [{msg_type}]")
    
    # Collect messages by topic
    topic_data = {topic: [] for topic in topic_types}
    
    print("\nReading messages...")
    msg_count = 0
    while reader.has_next():
        topic, data, timestamp = reader.read_next()
        msg_type_str = topic_types[topic]
        
        try:
            msg_class = get_message_type(msg_type_str)
            msg = deserialize_message(data, msg_class)
            
            # Convert based on message type
            if 'PoseStamped' in msg_type_str:
                row = pose_stamped_to_row(msg, timestamp)
            elif 'TwistStamped' in msg_type_str:
                row = twist_stamped_to_row(msg, timestamp)
            elif 'JointState' in msg_type_str:
                row = joint_state_to_row(msg, timestamp)
            elif 'Float64' in msg_type_str:
                row = float64_to_row(msg, timestamp)
            else:
                row = generic_to_row(msg, timestamp)
            
            topic_data[topic].append(row)
            msg_count += 1
            
        except Exception as e:
            print(f"  Warning: Failed to deserialize {topic}: {e}")
    
    print(f"Total messages read: {msg_count}")
    
    # Write CSV files
    print("\nWriting CSV files...")
    for topic, rows in topic_data.items():
        if not rows:
            print(f"  {topic}: No messages, skipping")
            continue
        
        # Create safe filename from topic
        safe_name = topic.replace('/', '_').strip('_') + '.csv'
        csv_path = output_dir / safe_name
        
        # Get all fieldnames from first row
        fieldnames = list(rows[0].keys())
        
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        
        print(f"  {csv_path.name}: {len(rows)} rows")
    
    print(f"\nDone! CSV files saved to: {output_dir}")
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    for topic, rows in topic_data.items():
        if rows:
            duration = (rows[-1]['timestamp_s'] - rows[0]['timestamp_s'])
            rate = len(rows) / duration if duration > 0 else 0
            print(f"{topic}")
            print(f"  Messages: {len(rows)}, Duration: {duration:.2f}s, Rate: {rate:.1f} Hz")


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 rosbag_to_csv.py <bag_folder> [output_dir]")
        print("\nExample:")
        print("  python3 rosbag_to_csv.py ball_catch_20241209_143000")
        print("  python3 rosbag_to_csv.py ball_catch_20241209_143000 ./my_csv_output")
        
        # List available bags in current directory
        print("\nAvailable bag folders in current directory:")
        for p in Path('.').iterdir():
            if p.is_dir() and (p / 'metadata.yaml').exists():
                print(f"  {p.name}")
        return
    
    bag_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None
    
    convert_bag_to_csv(bag_path, output_dir)


if __name__ == "__main__":
    main()

