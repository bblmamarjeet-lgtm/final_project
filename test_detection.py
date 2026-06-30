#!/usr/bin/env python3
"""
Test runner for the theft detection pipeline.
Runs cameradedection.py on test videos to verify the system is working.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def check_test_data():
    """Check if test videos exist."""
    videos_dir = Path("videos")
    theft_videos = list((videos_dir / "theft").glob("*.mp4")) if (videos_dir / "theft").exists() else []
    normal_videos = list((videos_dir / "normal").glob("*.mp4")) if (videos_dir / "normal").exists() else []
    
    return theft_videos, normal_videos


def run_detection(video_source, classifier_model=None, save_clips=True, show=True):
    """Run cameradedection.py on the given video source."""
    cmd = [
        "python",
        "cameradedection.py",
        "--video-source", str(video_source),
        "--save-dir", "clips/test",
    ]
    
    if classifier_model and Path(classifier_model).exists():
        cmd.extend(["--classifier-model", classifier_model])
        print(f"\n📊 Using classifier: {classifier_model}")
    else:
        print("\n🔍 Running pose-based detection only (no classifier)")
    
    if save_clips:
        cmd.append("--save-clips")
    if show:
        cmd.append("--show")
    
    print(f"\n{'='*70}")
    print("Running detection test...")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*70}\n")
    
    result = subprocess.run(cmd)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="Test theft detection on saved videos.")
    parser.add_argument("--video", default=None, help="Specific video file to test (optional).")
    parser.add_argument("--classifier", default="theft_classifier.pth", help="Path to trained classifier model.")
    parser.add_argument("--no-save", action="store_true", help="Don't save clips.")
    parser.add_argument("--no-show", action="store_true", help="Don't display video window.")
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("THEFT DETECTION TEST RUNNER")
    print("="*70)
    
    # Check test data
    theft_videos, normal_videos = check_test_data()
    
    if not theft_videos and not normal_videos:
        print("\n❌ No test videos found!")
        print("\nTo test the detection system, add videos to:")
        print("  - videos/normal/ (normal behavior examples)")
        print("  - videos/theft/  (theft behavior examples)")
        print("\nThen run: python test_detection.py")
        sys.exit(1)
    
    print(f"\n✅ Found {len(theft_videos)} theft video(s) and {len(normal_videos)} normal video(s)")
    
    # If specific video provided, test that
    if args.video:
        video_path = Path(args.video)
        if not video_path.exists():
            print(f"\n❌ Video not found: {args.video}")
            sys.exit(1)
        success = run_detection(
            video_path,
            classifier_model=args.classifier if not args.no_save else None,
            save_clips=not args.no_save,
            show=not args.no_show
        )
        if not success:
            print("\n❌ Detection test failed")
            sys.exit(1)
        print("\n✅ Detection test completed")
        return
    
    # Test theft videos
    if theft_videos:
        print(f"\n🎬 Testing {len(theft_videos)} theft video(s)...")
        for video in theft_videos[:1]:  # Test first video
            success = run_detection(
                video,
                classifier_model=args.classifier if not args.no_save else None,
                save_clips=not args.no_save,
                show=not args.no_show
            )
            if not success:
                print(f"\n⚠️ Test on {video.name} had issues")
    
    # Test normal videos (optional)
    if normal_videos and not args.no_show:
        print(f"\n🎬 Testing {len(normal_videos)} normal video(s)...")
        for video in normal_videos[:1]:  # Test first video
            success = run_detection(
                video,
                classifier_model=args.classifier if not args.no_save else None,
                save_clips=not args.no_save,
                show=not args.no_show
            )
    
    print("\n" + "="*70)
    print("✅ TEST COMPLETE")
    print("="*70)
    print("\nSaved clips are in: clips/test/")
    print("\nNext steps:")
    print("1. Review saved clips and screenshots to verify detection quality")
    print("2. If ready, connect a camera and run:")
    print("   python cameradedection.py --camera-index 0 --save-clips --save-screenshots --show")


if __name__ == "__main__":
    main()
