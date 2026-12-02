"""Original Device API CI invocations and failure propagation."""
import shlex
import unittest
import test_kunlunxin_ci as fixture


class DeviceSignalCiTest(unittest.TestCase):
    def calls(self, platform, failure=''):
        result, log = fixture.KunlunXinUnitDispatchTest().run_mock_suite(
            'device_api_unified_ir', failure, unified_ir_platform=platform)
        self.assertNotIn('signal ownership ', log)
        calls = [(label, shlex.split(args))
                 for label, args in (line.split('|', 1) for line in log.splitlines())
                 if label.startswith('unified IR ')]
        for _, args in calls:
            apps = [[]]
            for arg in args:
                if arg == ':':
                    apps.append([])
                else:
                    apps[-1].append(arg)
            for app in apps:
                self.assertEqual(app.count('FLAGCX_GDA_ENABLE=0'), 1)
            self.assertFalse(any(arg.startswith('FLAGCX_DEVNET_ENABLE') for arg in args))
        return result, calls

    def test_cuda_retains_the_four_original_invocations(self):
        result, calls = self.calls('cuda')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([label for label, _ in calls], [
            'unified IR intra', 'unified IR inter',
            'unified IR intra forced fallback', 'unified IR inter forced fallback'])
        for label, args in calls:
            for name in ('FLAGCX_TEST_CONTEXTS', 'FLAGCX_TEST_SIGNAL_REPEATS',
                         'FLAGCX_TEST_SIGNAL_SKEW'):
                self.assertFalse(any(arg.startswith(name + '=') for arg in args))
            self.assertEqual('FLAGCX_DEVICE_ONE_SIDED_FORCE_NET=1' in args,
                             'forced fallback' in label)
            self.assertEqual(args[-8:], ['-b', '1K', '-e',
                                        '2K' if 'forced fallback' in label else '16M',
                                        '-f', '2', '-R', '1'])

    def test_klx_retains_intra_only_capability_gate(self):
        result, calls = self.calls('kunlunxin')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], 'unified IR intra')
        self.assertTrue(all('XSHMEM_SYMMETRIC_SIZE' in args for _, args in calls))

    def test_unified_ir_failure_stops_remaining_invocations(self):
        failure = 'unified IR inter'
        result, calls = self.calls('cuda', failure)
        self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
        self.assertEqual(calls[-1][0], failure)
        self.assertEqual(len(calls), 2)


if __name__ == '__main__':
    unittest.main()
