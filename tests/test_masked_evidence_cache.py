"""Closed masked-RGB evidence caching, using real PNGs and a CPU callback.

The callback is a generated fixture, never a fabricated real dense detector.
"""
import dataclasses
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

import cv2
import numpy as np
import torch

from motionttt.contracts import ObservationBundle
from motionttt.observations.extraction import (
    ExtractedEvidence, FixedImageRectangle, MaskedRGBExtractor,
)


class CountingRGBFixture:
    def __init__(self, features=True):
        self.calls=0
        self.configuration_revision=1
        self.features=features

    def fingerprint(self):
        return {"kind":"synthetic_rgb_callback_fixture",
                "configuration_revision":self.configuration_revision,
                "features":self.features}

    def __call__(self,rgb,calibration):
        self.calls+=1
        forbidden={"uv","confidence","features","labels","motion","rgb_paths"}
        if forbidden & set(calibration):
            raise AssertionError("The extractor received forbidden original/GT fields")
        t,n=calibration["allowed_mask"].shape
        # Fixed generated topology, with fresh signal determined only by pixels.
        signal=rgb.float().mean((1,2))/255.
        uv=torch.stack((torch.arange(1,n+1,dtype=torch.float32),
                        torch.arange(2,n+2,dtype=torch.float32)),-1)[None].repeat(t,1,1)
        confidence=torch.full((t,n),.8)
        visible=(rgb.reshape(t,-1).ne(0).any(-1)&calibration["frame_valid"])[:,None].expand(t,n).clone()
        return ExtractedEvidence(uv,confidence,
            signal if self.features else None,visible,"generated_rgb_fixture_only")


def fixture(root,t=4,n=3,padding=False):
    paths=[]
    for index in range(t):
        path=root/f"frame_{index}.png"
        image=np.full((12,16,3),40+index*30,dtype=np.uint8)
        cv2.imwrite(str(path),image)
        paths.append(str(path))
    valid=torch.ones(t,dtype=torch.bool)
    times=torch.arange(t,dtype=torch.float64)/30
    visible=torch.ones(t,n,dtype=torch.bool)
    visible[0,0]=False  # Natural missing point; visible RGB must stay intact.
    if padding:
        valid[-1]=False;visible[-1]=False;times[-1]=float("nan")
        paths[-1]=str(root/"missing_padding_is_not_read.png")
    obs=ObservationBundle(
        "fixture","person","source",torch.full((t,n,2),999.),torch.full((t,n),.9),
        visible,torch.tensor([[20.,0.,8.],[0.,20.,6.],[0.,0.,1.]]).repeat(t,1,1),
        torch.eye(4).repeat(t,1,1),torch.tensor([16.,12.]).repeat(t,1),
        times,torch.arange(100,100+t),valid,torch.full((n,),1./n),
        torch.full((t,7),777.),tuple(paths),torch.eye(n),
        {"protocol":"synthetic_math","timestamps_verified":not padding,
         "time_units":"seconds","coordinate_system":"first-camera",
         "labels":"SENSITIVE_TRAIN_LABEL_MARKER"},
    ).validate()
    allowed=visible.clone();allowed[1,1]=False
    return obs,allowed


class MaskedEvidenceCacheProperties(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.directory=tempfile.TemporaryDirectory()
        self.root=Path(self.directory.name)
        self.obs,self.allowed=fixture(self.root)
        self.plugin=CountingRGBFixture()
        self.extractor=MaskedRGBExtractor(self.plugin,version="fixture-v1",resources={},
                                          cache_root=self.root/"cache")

    def tearDown(self):
        self.directory.cleanup()

    def test_cold_hot_closed_cache_and_current_sanitize(self):
        first=self.extractor.extract(self.obs,self.allowed,seed=5)
        key=self.extractor.last_cache_key
        self.assertEqual(self.plugin.calls,1)
        self.assertEqual(self.extractor.plugin_calls,1)
        self.assertEqual(self.extractor.cache_misses,1)
        self.assertFalse(self.extractor.last_cache_hit)
        hot=self.extractor.extract(self.obs,self.allowed,seed=5)
        self.assertEqual(self.plugin.calls,1)
        self.assertEqual(self.extractor.cache_hits,1)
        self.assertTrue(self.extractor.last_cache_hit)
        self.assertEqual(key,self.extractor.last_cache_key)
        for name in ("uv","confidence","features","reliable_visible"):
            torch.testing.assert_close(getattr(first,name),getattr(hot,name),atol=0,rtol=0)
        # Natural H point is excluded, with other pixels/detections retained.
        self.assertEqual(int(torch.count_nonzero(hot.uv[0,0])),0)
        self.assertTrue(bool(hot.reliable_visible[0,1]))
        # A partial structural M erases the whole RGB frame; no original UV/conf
        # is backfilled for the still-permitted points on that erased frame.
        self.assertEqual(int(torch.count_nonzero(hot.uv[1])),0)
        self.assertEqual(int(torch.count_nonzero(hot.confidence[1])),0)
        self.assertFalse(bool(hot.reliable_visible[1].any()))
        self.assertTrue(bool((hot.features[0]>0).all()))
        manifest=self.root/"cache"/(key+".json")
        contents=manifest.read_text()
        self.assertNotIn("SENSITIVE_TRAIN_LABEL_MARKER",contents)
        self.assertNotIn("rgb_paths",contents)
        info=json.loads(contents)
        self.assertFalse(info["contains_labels"])
        self.assertEqual(info["cached_components"],["frozen_masked_rgb_evidence"])
        with np.load(self.root/"cache"/(key+".npz"),allow_pickle=False) as values:
            self.assertEqual(set(values.files),
                {"uv","confidence","features","reliable_visible","reliability_source"})
            self.assertLess(float(values["uv"].max()),16.)
            self.assertLess(float(values["features"].max()),1.)
            self.assertEqual(values["reliability_source"].dtype.kind,"U")

    def test_rgb_pixel_permission_survives_natural_missing_but_not_structural_targets(self):
        from motionttt.observations.corruption import permitted_context, assert_feature_permission
        evidence=self.extractor.extract(self.obs,self.allowed,seed=5)
        closed=permitted_context(evidence,evidence.reliable_visible,"rgb_occlusion")
        self.assertTrue(bool(closed.feature_allowed[0]))
        self.assertGreater(int(torch.count_nonzero(closed.features[0])),0)
        self.assertFalse(bool(closed.feature_allowed[1]))
        self.assertEqual(int(torch.count_nonzero(closed.features[1])),0)
        assert_feature_permission(closed,"rgb_occlusion")
        # Removing another reliable target AFTER extraction cannot reuse its RGB.
        reduced=evidence.reliable_visible.clone();reduced[2,0]=False
        reclosing=permitted_context(evidence,reduced,"rgb_occlusion")
        self.assertEqual(int(torch.count_nonzero(reclosing.features[2])),0)
        legacy=dataclasses.replace(evidence,feature_allowed=None)
        legacy_closed=permitted_context(legacy,legacy.reliable_visible,"rgb_occlusion")
        self.assertEqual(int(torch.count_nonzero(legacy_closed.features[0])),0)

    def test_hidden_original_values_and_hidden_pixels_do_not_change_key(self):
        self.extractor.extract(self.obs,self.allowed,seed=5)
        key=self.extractor.last_cache_key
        uv=self.obs.uv.clone();uv[~self.allowed]=-12345.
        confidence=self.obs.confidence.clone();confidence[~self.allowed]=.1
        changed=dataclasses.replace(self.obs,uv=uv,confidence=confidence,
                                   features=torch.full_like(self.obs.features,-4567.),
                                   metadata={**self.obs.metadata,"labels":"ANOTHER_TRAIN_LABEL"})
        # Only pixels of a frame fully erased by the same structural M change.
        cv2.imwrite(self.obs.rgb_paths[1],np.full((12,16,3),249,dtype=np.uint8))
        self.extractor.extract(changed,self.allowed,seed=5)
        self.assertEqual(self.extractor.last_cache_key,key)
        self.assertEqual(self.plugin.calls,1)
        self.assertEqual(self.extractor.cache_hits,1)

    def test_seed_camera_time_topology_mask_and_plugin_config_miss(self):
        self.extractor.extract(self.obs,self.allowed,seed=5)
        keys={self.extractor.last_cache_key}
        changes=[]
        changes.append((self.obs,self.allowed,6))
        camera=self.obs.T_camera_from_world.clone();camera[2,0,3]=.2
        changes.append((dataclasses.replace(self.obs,T_camera_from_world=camera),self.allowed,5))
        changes.append((dataclasses.replace(self.obs,timestamps=self.obs.timestamps+.001),self.allowed,5))
        root=self.obs.root_weights.clone();root[0]+=.1;root[1]-=.1
        changes.append((dataclasses.replace(self.obs,root_weights=root),self.allowed,5))
        joints=self.obs.joint_regressor.clone();joints[0]=joints[1]
        changes.append((dataclasses.replace(self.obs,joint_regressor=joints),self.allowed,5))
        allowed=self.allowed.clone();allowed[2,2]=False
        changes.append((self.obs,allowed,5))
        for obs,mask,seed in changes:
            self.extractor.extract(obs,mask,seed=seed)
            self.assertNotIn(self.extractor.last_cache_key,keys)
            keys.add(self.extractor.last_cache_key)
        self.plugin.configuration_revision=2
        self.extractor.extract(self.obs,self.allowed,seed=5)
        self.assertNotIn(self.extractor.last_cache_key,keys)
        self.assertEqual(self.plugin.calls,8)
        self.assertEqual(self.extractor.cache_misses,8)
        self.assertEqual(self.extractor.cache_hits,0)

    def test_resource_source_versions_and_cache_path_semantics(self):
        resource=self.root/"fixture_resource.bin";resource.write_bytes(b"fixture weights v1")
        other=self.root/"same_resource_elsewhere.bin";other.write_bytes(resource.read_bytes())
        first=MaskedRGBExtractor(CountingRGBFixture(),version="fixture-v1",resources={"network":str(resource)},
                                  cache_root=self.root/"cache")
        relocated=MaskedRGBExtractor(CountingRGBFixture(),version="fixture-v1",resources={"network":str(other)},
                                      cache_root=self.root/"cache")
        first.extract(self.obs,self.allowed,seed=5)
        relocated.extract(self.obs,self.allowed,seed=5)
        self.assertEqual(first.last_cache_key,relocated.last_cache_key)
        self.assertEqual(relocated.plugin_calls,0)
        self.assertNotIn(str(self.root),json.dumps(first.fingerprint()))
        version=MaskedRGBExtractor(CountingRGBFixture(),version="fixture-v2",resources={"network":str(resource)},
                                    cache_root=self.root/"cache")
        version.extract(self.obs,self.allowed,seed=5)
        self.assertNotEqual(first.last_cache_key,version.last_cache_key)
        resource.write_bytes(b"fixture weights v2")
        weights=MaskedRGBExtractor(CountingRGBFixture(),version="fixture-v1",resources={"network":str(resource)},
                                    cache_root=self.root/"cache")
        weights.extract(self.obs,self.allowed,seed=5)
        self.assertNotEqual(first.last_cache_key,weights.last_cache_key)
        weights.source_sha256="another-explicit-source-sha"
        old=weights.last_cache_key;weights.extract(self.obs,self.allowed,seed=5)
        self.assertNotEqual(old,weights.last_cache_key)

    def test_sha_crc_shape_dtype_and_incomplete_cache_fail_without_plugin(self):
        def seed_cache():
            plugin=CountingRGBFixture()
            extractor=MaskedRGBExtractor(plugin,version="fixture-v1",resources={},
                                           cache_root=self.root/"corrupt")
            extractor.extract(self.obs,self.allowed,seed=5)
            key=extractor.last_cache_key
            return extractor,plugin,self.root/"corrupt"/(key+".npz"),self.root/"corrupt"/(key+".json")
        for failure in ("sha","crc","shape","dtype","incomplete"):
            extractor,plugin,path,manifest=seed_cache()
            info=json.loads(manifest.read_text())
            if failure=="sha":
                path.write_bytes(path.read_bytes()+b"unexpected tail")
            elif failure=="crc":
                blob=bytearray(path.read_bytes())
                header=blob.find(bytes((80,75,1,2)))
                self.assertGreaterEqual(header,0)
                original=struct.unpack_from("<I",blob,header+16)[0]
                struct.pack_into("<I",blob,header+16,original^1)
                path.write_bytes(blob)
                info["evidence_sha256"]=hashlib.sha256(blob).hexdigest()
                manifest.write_text(json.dumps(info))
            elif failure in ("shape","dtype"):
                info["arrays"]["uv"][failure]=[1] if failure=="shape" else "int32"
                manifest.write_text(json.dumps(info))
            else:
                manifest.unlink()
            with self.assertRaises(RuntimeError):
                extractor.extract(self.obs,self.allowed,seed=5)
            self.assertEqual(plugin.calls,1)
            self.assertEqual(extractor.cache_hits,0)
            for item in (path,manifest,path.with_suffix(".lock")):
                if item.exists():item.unlink()

    def test_padding_none_features_and_cache_disable_backward_compatible(self):
        obs,allowed=fixture(self.root,t=5,padding=True)
        plugin=CountingRGBFixture(features=False)
        extractor=MaskedRGBExtractor(plugin,version="fixture-none",resources={})
        extractor.extract(obs,allowed,seed=8)
        extractor.extract(obs,allowed,seed=8)
        self.assertEqual(plugin.calls,2)
        self.assertIsNone(extractor.last_cache_key)
        self.assertEqual(extractor.cache_hits,0)
        self.assertIs(extractor.set_cache_root(self.root/"cache_none"),extractor)
        first=extractor.extract(obs,allowed,seed=8)
        hot=extractor.extract(obs,allowed,seed=8)
        self.assertEqual(plugin.calls,3)
        self.assertEqual(extractor.cache_hits,1)
        self.assertIsNone(first.features);self.assertIsNone(hot.features)
        self.assertTrue(torch.isnan(hot.timestamps[-1]))
        self.assertFalse(bool(hot.reliable_visible[-1].any()))
        self.assertEqual(int(torch.count_nonzero(hot.uv[-1])),0)
        self.assertEqual(int(torch.count_nonzero(hot.confidence[-1])),0)
        extractor.set_cache_root(None)
        extractor.extract(obs,allowed,seed=8)
        self.assertEqual(plugin.calls,4)
        self.assertIsNone(extractor.last_cache_key)


if __name__=="__main__":
    unittest.main()
