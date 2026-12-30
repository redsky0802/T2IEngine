#!/bin/bash

echo "0" | sudo tee /sys/class/drm/card0/device/gpu_od/fan_ctrl/fan_zero_rpm_enable
echo "c" | sudo tee /sys/class/drm/card0/device/gpu_od/fan_ctrl/fan_zero_rpm_enable
