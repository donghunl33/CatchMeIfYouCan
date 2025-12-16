#!/usr/bin/env python3
"""
Convert ROS2 bag files to CSV format using sqlite3 directly.
Usage: python3 rosbag_to_csv_sqlite.py <bag_folder>
"""

import sys
import os
import csv
import sqlite3
import yaml
from pathlib import Path
from struct import unpack

def read_bag_metadata(bag_path: Path):
    """Read bag metadata.yaml to get topic info."""
    metadata_file = bag_path / "metadata.yaml"
    if not metadata_file.exists():
        return None
    with open(metadata_file) as f:
        return yaml.safe_load(f)

def find_db_file(bag_path: Path):
    """Find the .db3 file in the bag folder."""
    for f in bag_path.iterdir():
        if f.suffix == '.db3':
            return f
    return None

def parse_pose_stamped(data):
    """Parse PoseStamped message from CDR serialization."""
    try:
        # CDR format: header (stamp, frame_id) + pose (position + orientation)
        # Skip encapsulation header (4 bytes)
        offset = 4
        
        # Header.stamp (sec: int32, nanosec: uint32)
        sec = unpack('<i', data[offset:offset+4])[0]
        offset += 4
        nanosec = unpack('<I', data[offset:offset+4])[0]
        offset += 4
        
        # Header.frame_id (string: length + data)
        frame_id_len = unpack('<I', data[offset:offset+4])[0]
        offset += 4
        frame_id = data[offset:offset+frame_id_len-1].decode('utf-8')  # -1 for null terminator
        offset += frame_id_len
        # Align to 8 bytes for doubles
        offset = (offset + 7) & ~7
        
        # Pose.position (x, y, z: float64)
        pos_x = unpack('<d', data[offset:offset+8])[0]
        offset += 8
        pos_y = unpack('<d', data[offset:offset+8])[0]
        offset += 8
        pos_z = unpack('<d', data[offset:offset+8])[0]
        offset += 8
        
        # Pose.orientation (x, y, z, w: float64)
        ori_x = unpack('<d', data[offset:offset+8])[0]
        offset += 8
        ori_y = unpack('<d', data[offset:offset+8])[0]
        offset += 8
        ori_z = unpack('<d', data[offset:offset+8])[0]
        offset += 8
        ori_w = unpack('<d', data[offset:offset+8])[0]
        
        return {
            'sec': sec,
            'nanosec': nanosec,
            'frame_id': frame_id,
            'pos_x': pos_x,
            'pos_y': pos_y,
            'pos_z': pos_z,
            'ori_x': ori_x,
            'ori_y': ori_y,
            'ori_z': ori_z,
            'ori_w': ori_w,
        }
    except Exception as e:
        return None

def parse_twist_stamped(data):
    """Parse TwistStamped message from CDR serialization."""
    try:
        offset = 4  # Skip encapsulation
        
        # Header
        sec = unpack('<i', data[offset:offset+4])[0]
        offset += 4
        nanosec = unpack('<I', data[offset:offset+4])[0]
        offset += 4
        
        frame_id_len = unpack('<I', data[offset:offset+4])[0]
        offset += 4
        frame_id = data[offset:offset+frame_id_len-1].decode('utf-8')
        offset += frame_id_len
        offset = (offset + 7) & ~7
        
        # Twist.linear
        lin_x = unpack('<d', data[offset:offset+8])[0]
        offset += 8
        lin_y = unpack('<d', data[offset:offset+8])[0]
        offset += 8
        lin_z = unpack('<d', data[offset:offset+8])[0]
        offset += 8
        
        # Twist.angular
        ang_x = unpack('<d', data[offset:offset+8])[0]
        offset += 8
        ang_y = unpack('<d', data[offset:offset+8])[0]
        offset += 8
        ang_z = unpack('<d', data[offset:offset+8])[0]
        
        return {
            'sec': sec,
            'nanosec': nanosec,
            'frame_id': frame_id,
            'linear_x': lin_x,
            'linear_y': lin_y,
            'linear_z': lin_z,
            'angular_x': ang_x,
            'angular_y': ang_y,
            'angular_z': ang_z,
        }
    except:
        return None

def parse_joint_state(data):
    """Parse JointState message from CDR serialization."""
    try:
        offset = 4  # Skip encapsulation
        
        # Header
        sec = unpack('<i', data[offset:offset+4])[0]
        offset += 4
        nanosec = unpack('<I', data[offset:offset+4])[0]
        offset += 4
        
        frame_id_len = unpack('<I', data[offset:offset+4])[0]
        offset += 4
        offset += frame_id_len
        
        # Align
        offset = (offset + 3) & ~3
        
        # name array
        num_names = unpack('<I', data[offset:offset+4])[0]
        offset += 4
        names = []
        for _ in range(num_names):
            name_len = unpack('<I', data[offset:offset+4])[0]
            offset += 4
            name = data[offset:offset+name_len-1].decode('utf-8')
            names.append(name)
            offset += name_len
            offset = (offset + 3) & ~3
        
        # Align to 8 bytes for doubles
        offset = (offset + 7) & ~7
        
        # position array
        num_pos = unpack('<I', data[offset:offset+4])[0]
        offset += 4
        offset = (offset + 7) & ~7
        positions = []
        for _ in range(num_pos):
            positions.append(unpack('<d', data[offset:offset+8])[0])
            offset += 8
        
        # velocity array
        num_vel = unpack('<I', data[offset:offset+4])[0]
        offset += 4
        offset = (offset + 7) & ~7
        velocities = []
        for _ in range(num_vel):
            velocities.append(unpack('<d', data[offset:offset+8])[0])
            offset += 8
        
        # effort array
        num_eff = unpack('<I', data[offset:offset+4])[0]
        offset += 4
        offset = (offset + 7) & ~7
        efforts = []
        for _ in range(num_eff):
            efforts.append(unpack('<d', data[offset:offset+8])[0])
            offset += 8
        
        result = {'sec': sec, 'nanosec': nanosec}
        for i, name in enumerate(names):
            safe_name = name.replace('/', '_')
            if i < len(positions):
                result[f'{safe_name}_pos'] = positions[i]
            if i < len(velocities):
                result[f'{safe_name}_vel'] = velocities[i]
            if i < len(efforts):
                result[f'{safe_name}_effort'] = efforts[i]
        
        return result
    except Exception as e:
        return None

def parse_float64(data):
    """Parse Float64 message."""
    try:
        offset = 4  # Skip encapsulation
        value = unpack('<d', data[offset:offset+8])[0]
        return {'data': value}
    except:
        return None

def convert_bag_to_csv(bag_path: str, output_dir: str = None):
    """Convert a ROS2 bag to CSV files."""
    bag_path = Path(bag_path)
    if not bag_path.exists():
        print(f"Error: Bag path '{bag_path}' does not exist")
        return
    
    db_file = find_db_file(bag_path)
    if not db_file:
        print(f"Error: No .db3 file found in '{bag_path}'")
        return
    
    # Output directory
    if output_dir is None:
        output_dir = bag_path.parent / f"{bag_path.name}_csv"
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Converting: {bag_path}")
    print(f"Database:   {db_file}")
    print(f"Output to:  {output_dir}")
    
    # Connect to sqlite
    conn = sqlite3.connect(str(db_file))
    cursor = conn.cursor()
    
    # Get topics
    cursor.execute("SELECT id, name, type FROM topics")
    topics = {row[0]: {'name': row[1], 'type': row[2]} for row in cursor.fetchall()}
    
    print(f"\nTopics found: {len(topics)}")
    for tid, info in topics.items():
        print(f"  {info['name']} [{info['type']}]")
    
    # Process each topic
    for topic_id, topic_info in topics.items():
        topic_name = topic_info['name']
        topic_type = topic_info['type']
        
        # Get messages
        cursor.execute("SELECT timestamp, data FROM messages WHERE topic_id = ?", (topic_id,))
        rows = cursor.fetchall()
        
        if not rows:
            print(f"  {topic_name}: No messages")
            continue
        
        # Parse messages based on type
        parsed_rows = []
        for timestamp, data in rows:
            parsed = None
            if 'PoseStamped' in topic_type:
                parsed = parse_pose_stamped(data)
            elif 'TwistStamped' in topic_type:
                parsed = parse_twist_stamped(data)
            elif 'JointState' in topic_type:
                parsed = parse_joint_state(data)
            elif 'Float64' in topic_type:
                parsed = parse_float64(data)
            
            if parsed:
                parsed['timestamp_ns'] = timestamp
                parsed['timestamp_s'] = timestamp / 1e9
                parsed_rows.append(parsed)
        
        if not parsed_rows:
            print(f"  {topic_name}: Failed to parse ({len(rows)} raw messages)")
            continue
        
        # Write CSV
        safe_name = topic_name.replace('/', '_').strip('_') + '.csv'
        csv_path = output_dir / safe_name
        
        fieldnames = ['timestamp_ns', 'timestamp_s'] + [k for k in parsed_rows[0].keys() 
                                                        if k not in ['timestamp_ns', 'timestamp_s']]
        
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(parsed_rows)
        
        duration = (parsed_rows[-1]['timestamp_s'] - parsed_rows[0]['timestamp_s']) if len(parsed_rows) > 1 else 0
        rate = len(parsed_rows) / duration if duration > 0 else 0
        print(f"  {csv_path.name}: {len(parsed_rows)} rows, {duration:.2f}s, {rate:.1f} Hz")
    
    conn.close()
    print(f"\nDone! CSV files saved to: {output_dir}")

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 rosbag_to_csv_sqlite.py <bag_folder> [output_dir]")
        print("\nAvailable bag folders:")
        for p in sorted(Path('.').iterdir()):
            if p.is_dir() and (p / 'metadata.yaml').exists():
                print(f"  {p.name}")
        return
    
    bag_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None
    convert_bag_to_csv(bag_path, output_dir)

if __name__ == "__main__":
    main()

