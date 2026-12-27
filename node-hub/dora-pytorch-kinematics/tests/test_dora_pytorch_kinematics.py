"""Test module for dora_pytorch_kinematics package."""

import pytest


def test_import_main():
    """Test importing and running the main function."""
    from dora_pytorch_kinematics.main import main

    # Check that everything is working, and catch Dora RuntimeError
    # as we're not running in a Dora dataflow.
    with pytest.raises(RuntimeError):
        main()


URDF = """
<robot name="arm">
  <link name="base"/>
  <link name="tool"/>
  <joint name="shoulder" type="revolute">
    <parent link="base"/>
    <child link="tool"/>
    <origin xyz="0 0 0.5"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3" upper="3" effort="1" velocity="1"/>
  </joint>
</robot>
"""


def test_unreachable_xyzquat_target_is_skipped(tmp_path, monkeypatch):
    """An xyzquat target out of reach gets no output and the next input is handled."""
    import pyarrow as pa

    from dora_pytorch_kinematics import main as kinematics

    class FakeNode(list):
        """A list of events, iterated by main() in place of a dora node."""

        def send_output(self, _output_id, _data, metadata):
            sent.append(metadata["encoding"])

    sent = []
    events = FakeNode(
        {
            "type": "INPUT",
            "id": "pose",
            "value": pa.array(value, type=pa.float32()),
            "metadata": {"encoding": encoding},
        }
        for encoding, value in [
            ("xyzquat", [5.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            ("jointstate", [0.0]),
        ]
    )
    urdf = tmp_path / "arm.urdf"
    urdf.write_text(URDF)
    monkeypatch.setenv("URDF_PATH", str(urdf))
    monkeypatch.setenv("END_EFFECTOR_LINK", "tool")
    monkeypatch.setattr(kinematics, "Node", lambda: events)

    kinematics.main()

    assert sent == ["xyzrpy"]
