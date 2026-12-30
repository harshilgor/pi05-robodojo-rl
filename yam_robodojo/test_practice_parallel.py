import unittest
from threading import Barrier, Thread
from multiprocessing.connection import Pipe
from unittest.mock import Mock, patch
import practice_parallel as p


class TestParallel(unittest.TestCase):
    def test_idle_connection_does_not_block(self):
        a,x=Pipe()
        b,y=Pipe()
        listener=Mock()
        listener.accept.side_effect=[x,y,StopIteration()]
        with self.assertRaises(StopIteration):
            p.serve(listener,lambda n: n*2)
        for conn,n in [(b,2),(a,1),(b,3)]:
            conn.send(n)
            self.assertTrue(conn.poll(2))
            self.assertEqual(conn.recv(),n*2)
        a.close()
        b.close()

    def test_workers_overlap(self):
        barrier=Barrier(2,timeout=3)
        def worker(root,task,target):
            barrier.wait()
            return task!='failed'
        with patch.object(p,'collect',worker):
            self.assertTrue(p.run(None,['a','b'],2,1))
            self.assertFalse(p.run(None,['a','failed'],2,1))
            with self.assertRaises(ValueError):
                p.run(None,['a','a'],2,1)

