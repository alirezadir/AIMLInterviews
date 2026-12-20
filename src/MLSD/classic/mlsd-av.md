# Autonomous-Vehicle Perception and Prediction

[← Back to Classic ML System Design](../classic-ml-system-design.md)

> Design ML components for a self-driving car, with a worked example: predicting whether a pedestrian is about to jaywalk. **Core pattern:** real-time multi-sensor perception → behavior prediction → planning, under hard latency and safety limits.

This page has two parts: a primer on the autonomous-driving stack, then a full interview-style design for one component.

## Part 1. The autonomous-driving stack

A self-driving car drives with little or no human intervention. Autonomy levels range from driver assistance (level 1–2) to full autonomy (level 5).

### Sensors

| Sensor | Gives | Weaknesses |
| --- | --- | --- |
| Camera | Rich color and texture for classification, segmentation, traffic-light state | Night, glare, fog, heavy rain; no direct depth |
| LiDAR | 3D point cloud with accurate depth; works in the dark | Degraded by rain and fog; expensive |
| Radar | Range and velocity in any weather | Noisy, low spatial resolution, interference |
| Audio | Sirens and horns | Narrow use |

### Stack

| Stage | Job | Latency budget |
| --- | --- | --- |
| **Perception** | Raw sensor data → a model of the world: detect and track objects (vehicles, pedestrians, signs, lanes, lights), segment drivable space, localize the car | Milliseconds to tens of ms |
| **Behavior prediction** | Forecast the future trajectories of other agents | Tens of ms |
| **Planning** | Choose a maneuver and generate a safe trajectory | Tens of ms |
| **Control** | Turn the trajectory into steering, throttle and brake commands | Milliseconds |

### Perception building blocks

- **2D detection.** Two-stage detectors (Faster R-CNN, Mask R-CNN) propose regions, then classify them. One-stage detectors (YOLO, SSD, RetinaNet with focal loss) predict boxes directly and suit real time. Transformer detectors ([DETR](https://github.com/facebookresearch/detr)) predict a set of objects without hand-built proposals or non-maximum suppression (NMS). DETR uses a CNN backbone and a transformer encoder–decoder whose object queries each output one class and box, so it handles a varying number of objects. Classic detectors instead remove duplicate boxes with NMS. See [object detection](./mlsd-object-detection.md) for more.
- **3D detection.** From point clouds: 3D convolutions on voxels, or 2D convolutions on a bird's-eye-view (BEV) projection. Camera-only systems lift image features into BEV.
- **Tracking.** Kalman filters (EKF), or learned trackers such as SORT and DeepSORT; TrackFormer extends DETR to tracking.
- **Segmentation.** Semantic (a class per pixel) and instance (a class and identity per pixel).
- **Localization.** Estimate the car's position and heading (visual odometry, learned models such as PoseNet and VLocNet++), usually against an HD map.
- **Radar processing.** Radar returns are noisy and need cleanup (thresholding, FFT-based processing) before fusion.

### Behavior prediction

Predict where each agent will be over the next few seconds. Inputs are the agent's history from perception plus the HD map. Common representations:

- **Rasterized BEV image** of the scene and history → CNN (optionally an LSTM over frames) → future positions with uncertainty.
- **Vectorized map** of lanes and agents → graph neural network or transformer.

The hard part is **multimodality**: a car at an intersection may turn left or go straight. Models predict several trajectories with probabilities (multi-head, anchor- or goal-based) rather than one average path.

### Planning

Given the route, the map and predictions, propose candidate trajectories, check them (collisions, red lights, comfort), then rank and pick one. Approaches range from optimization and search to imitation learning and hierarchical RL (a high-level planner picks "yield" or "change lane"; a low-level planner executes).

### Joint models

| Model | Combines | Idea |
| --- | --- | --- |
| Fast and Furious (Uber) | Detection, tracking, short-term forecasting | Voxelized LiDAR in BEV with time as a channel; a single-stage detector regresses boxes for current and future frames |
| IntentNet (Uber) | Detection, intent, trajectory | Fuses LiDAR BEV with a rasterized HD map; predicts 8 intent classes (keep lane, turn left, …) |
| ChauffeurNet (Waymo) | Prediction and planning | Imitation learning on a mid-level BEV representation |
| Wayve "Learning to drive in a day" | End to end | RL learns lane following from scratch in under 20 minutes, without an HD map or hand-written rules |
| Wayve "Learning to drive like a human" | End to end | Imitation learning plus RL, with auxiliary tasks (segmentation, depth, optical flow) for a better scene representation |

**Fast and Furious in more detail.** LiDAR is quantized into a 3D voxel grid, height becomes the channel dimension, and time is a fourth dimension. Temporal information is merged either at the first layer (early fusion) or gradually (late fusion, which captures higher-level motion). Like SSD, it places predefined boxes at each feature-map location; one branch classifies each box as vehicle or not, and another regresses its box for the current frame and n − 1 future frames.

## Part 2. Worked example: will this pedestrian jaywalk?

### 1. Clarify the problem

- Jaywalking: crossing a road away from a crosswalk or intersection.
- Goal: predict, in real time, whether a detected pedestrian will start jaywalking within a short horizon T (about 1 second).
- Is this for the car's planner or for a fixed traffic camera? Assume the car.
- Do we have an onboard detector and tracker? Assume yes.

Pedestrians are harder than vehicles: their next move depends on body pose, gaze, activity and group behavior.

### 2. Requirements

| Requirement | Target |
| --- | --- |
| Latency | Within the prediction budget (tens of ms) per frame, for all nearby pedestrians |
| Range | Pedestrians within ~100 m |
| Safety | High recall: a missed jaywalker is far worse than a false alarm, which only causes a cautious slowdown |

### 3. Frame it as an ML task

Binary classification per tracked pedestrian: P(jaywalk within T seconds), from the last k frames.

### 4. Metrics

| Level | Metrics |
| --- | --- |
| Component: detection | Precision and recall at an IoU threshold; AP and mAP across thresholds and classes |
| Component: jaywalking | Recall at a fixed false-positive rate, precision, F1, and how early the prediction fires before the crossing |
| End to end | Driver interventions per 1,000 miles; disagreement with expert drivers when replaying logged scenes in simulation |

### 5. Data

- **Collection.** Drive logs from varied cities, suburbs, weather, times of day and traffic; mine scenes with pedestrians within 100 m.
- **Labels.** Per frame: pedestrian box, pose, activity tags (walking, standing, looking, crossing) and attributes; per clip: weather and time of day; per track: whether and when the pedestrian started crossing outside a crosswalk.
- **Targeted collection.** In later iterations, pull scenes where a safety driver intervened for a pedestrian and label them first.
- **Auto-labeling.** Once a model exists, it pre-labels and humans correct, which scales labeling.
- **Splits and augmentation.** Split by drive (never by frame, to avoid leakage); augment brightness, blur, rotation and flips; synthesize rare scenarios in simulation or with generative models (GANs or diffusion).

### 6. Features

| Group | Features |
| --- | --- |
| Pedestrian, local | Cropped image sequence of the last k frames (for example detector features per box, such as Faster R-CNN fc6 vectors); pose keypoints (for example from OpenPose); activity |
| Pedestrian, motion | Box history, speed, heading, distance to the curb |
| Scene, global | Semantic segmentation of recent frames; nearby agents and their motion |
| Map | Crosswalk locations, road width, traffic-light state, lane geometry |
| Context | Location type (school zone, downtown), time of day |

### 7. Model

- **Visual encoder:** a CNN per frame plus a GRU over time (or a 3D CNN or video transformer) on the pedestrian crops and scene context.
- **Non-visual encoder:** a GRU over box, pose and speed history; embeddings for map and context features.
- **Fusion:** compare early, late and hierarchical fusion in ablations.
- **Activity recognition** (if not provided upstream): a 3D CNN, or a CNN plus GRU over the crops.
- **Head:** a fully connected classifier (or a random forest on fused features) for P(jaywalk). Train with binary cross-entropy, weighted toward positives. If detection is trained jointly, add its box regression (MSE or IoU) and classification losses.
- **Example architecture:** see [Pedestrian crossing intention prediction](https://github.com/OSU-Haolin/Pedestrian_Crossing_Intention_Prediction) for a published hierarchical-fusion model.
- Start from pretrained backbones; fine-tuning can begin with a few hundred 5–10 second clips at 30 fps.

### 8. Serving, rollout, and monitoring

- Optimize for the car's hardware with pruning, quantization and TensorRT.
- Validate in log replay and simulation before shadow mode on the road, then a limited rollout.
- Monitor recall on rare cases: occlusion (a pedestrian stepping out from behind a van, which some stacks handle with "hallucinated" agents), poor lighting, imprecise visual signals, groups and children. Feed hard cases back into labeling.
- The same model can also run on fixed traffic cameras, integrated with signals and surveillance systems, if the product is infrastructure rather than the car.

## 2026 update

- **End-to-end driving.** Several companies now train one large model from sensors to trajectories, sometimes with intermediate perception outputs kept for safety and debugging.
- **Vision-language-action (VLA) models.** VLMs adapted to driving can reason about rare scenes in language and output actions; see the multimodal section of [GenAI fundamentals](../../genai/llm-fundamentals.md#7-multimodal-and-generative-media).
- **Occupancy and BEV transformers.** Camera-first stacks predict 3D occupancy and BEV features directly from multiple cameras.
- **World models and simulation.** Generative world models create rare and dangerous scenarios for training and testing.

## Follow-up questions

- How would you handle a pedestrian occluded by a parked van?
- How would you set the decision threshold, given that false negatives are far more costly?
- How do you evaluate rare events when they appear a handful of times per thousand hours of driving?
- What changes if the system runs on a fixed traffic camera instead of a car?

## Further reading

- [End-to-End Object Detection with Transformers (DETR)](https://github.com/facebookresearch/detr)
- [Pedestrian crossing intention prediction (model architecture example)](https://github.com/OSU-Haolin/Pedestrian_Crossing_Intention_Prediction)
- [Behavior prediction and decision making in self-driving cars](https://medium.com/aiguys/behavior-prediction-and-decision-making-in-self-driving-cars-using-deep-learning-784761ed34af)
