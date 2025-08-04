import cv2
import numpy as np
from sklearn.cluster import DBSCAN

# Load the video
cap = cv2.VideoCapture("birds.mp4")

# Retrieve video properties
frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
fps = cap.get(cv2.CAP_PROP_FPS)

print(f'Video frames: {frames}')
print(f'Video height: {height}')
print(f'Video width: {width}')
print(f'Video fps: {fps}')

# First pass: Calculate edge background
edge_sum = np.zeros((height, width), dtype=np.float32)
frame_count = 0

while True:
    ret, img = cap.read()
    if not ret:
        break
    
    # Apply Gaussian Blur for smoothing
    blurred = cv2.GaussianBlur(img, (3, 3), 0)
    
    # Convert to grayscale
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    
    # Apply Canny edge detection
    edges = cv2.Canny(gray, 10, 20)
    
    # Add to sum
    edge_sum += edges
    frame_count += 1

# Calculate average (background)
edge_background = (edge_sum / frame_count).astype(np.uint8)

# Reset video to beginning
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

# Second pass: Process frames with background subtraction
previous_centroids = None

# Define minimum cluster size (adjust this value as needed)
MIN_CLUSTER_POINTS = 50  # Minimum number of points a cluster must have

while True:
    ret, img = cap.read()
    if not ret:
        break

    # Apply Gaussian Blur for smoothing
    blurred = cv2.GaussianBlur(img, (3, 3), 0)

    # Convert to grayscale
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)

    # Apply Canny edge detection
    edges = cv2.Canny(gray, 10, 20)
    
    # Subtract background
    edge_diff = cv2.absdiff(edges, edge_background)
    _, edge_thresh = cv2.threshold(edge_diff, 30, 255, cv2.THRESH_BINARY)

    # Find coordinates of non-zero (edge) points
    edge_points = np.column_stack(np.where(edge_thresh > 0))

    # Create visualization frame
    vis_frame = img.copy()
    
    # Debug window for edge processing
    debug_frame = np.hstack((edges, edge_background, edge_thresh))
    cv2.imshow('Edge Processing (Current | Background | Difference)', debug_frame)

    # Apply DBSCAN clustering
    current_centroids = []
    if len(edge_points) > 0:
        # Use original DBSCAN parameters
        clustering = DBSCAN(eps=50, min_samples=30).fit(edge_points)
        labels = clustering.labels_
        unique_labels = set(labels)

        # Process each cluster
        for label in unique_labels:
            if label == -1:
                continue  # Skip noise points

            # Get points in current cluster
            cluster_points = edge_points[labels == label]
            
            # Skip clusters that don't meet the minimum size requirement
            if len(cluster_points) < MIN_CLUSTER_POINTS:
                continue
                
            # Find bounding box
            min_x = np.min(cluster_points[:, 1])
            max_x = np.max(cluster_points[:, 1])
            min_y = np.min(cluster_points[:, 0])
            max_y = np.max(cluster_points[:, 0])
            
            # Calculate centroid
            centroid = np.mean(cluster_points, axis=0)
            current_centroids.append((centroid, (min_y, max_y, min_x, max_x)))
            
            # Draw bounding box
            cv2.rectangle(vis_frame, (min_x, min_y), (max_x, max_y), (0, 255, 0), 2)
            
            # Draw centroid
            centroid_x = int(centroid[1])
            centroid_y = int(centroid[0])
            cv2.circle(vis_frame, (centroid_x, centroid_y), 5, (0, 0, 255), -1)
            
            # Add cluster size text
            size_text = f"Points: {len(cluster_points)}"
            cv2.putText(vis_frame, size_text,
                      (centroid_x + 10, centroid_y + 20),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            
            # Calculate and display speed if we have previous centroids
            if previous_centroids is not None:
                # Find closest previous centroid
                min_dist = float('inf')
                matched_speed = None
                
                for prev_centroid, _ in previous_centroids:
                    dist = np.sqrt(np.sum((centroid - prev_centroid)**2))
                    if dist < min_dist:
                        min_dist = dist
                        speed = dist * fps  # pixels per second
                        matched_speed = speed
                
                if matched_speed is not None:
                    # Display speed near the object
                    speed_text = f"{matched_speed:.1f} px/s"
                    cv2.putText(vis_frame, speed_text, 
                              (centroid_x + 10, centroid_y - 10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # Show results
    cv2.imshow("Object Tracking", vis_frame)
     
    # Update previous centroids
    previous_centroids = current_centroids if current_centroids else None

    # Wait for 1 ms before moving to the next frame
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the video and close windows
cap.release()
cv2.destroyAllWindows()