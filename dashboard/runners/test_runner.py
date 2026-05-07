"""
Test runner – loads a trained checkpoint and runs one evaluation episode.
Outputs a single JSON result line to stdout.
"""
import argparse, json, os, sys

parser = argparse.ArgumentParser()
parser.add_argument('--algorithm',  default='DDPG')
parser.add_argument('--data',       required=True)
parser.add_argument('--parent',     required=True)
parser.add_argument('--checkpoint', default='')
args = parser.parse_args()

sys.path.insert(0, args.parent)
os.chdir(args.parent)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_eager_execution()
tf.logging.set_verbosity(tf.logging.ERROR)

from Camry_model_new import Camry_model


def _downsample(lst, n=500):
    """Return at most n evenly-spaced values from a list."""
    if len(lst) <= n:
        return lst
    step = len(lst) / n
    return [lst[int(i * step)] for i in range(n)]


# ─────────────────────────────────────────────────────────────────────────
# DDPG evaluation
# ─────────────────────────────────────────────────────────────────────────
def run_ddpg(spd_arr, accel_arr, total_km, checkpoint):
    S_DIM, A_DIM, A_BOUND = 3, 1, 1

    s_ph  = tf.placeholder(tf.float32, [None, S_DIM], 's')
    s__ph = tf.placeholder(tf.float32, [None, S_DIM], 's_')

    def _actor(x, scope):
        with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
            for units, name in ((200,'l1'), (100,'l2'), (50,'l3')):
                x = tf.layers.dense(x, units, tf.nn.relu, name=name)
            a = tf.layers.dense(x, A_DIM, tf.nn.sigmoid, name='a')
            return tf.multiply(a, A_BOUND, name='scaled')

    def _critic(s, a, scope):
        with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
            n1, n2, n3 = 200, 100, 50
            w1s = tf.get_variable('w1_s', [S_DIM, n1])
            w1a = tf.get_variable('w1_a', [A_DIM, n1])
            b1  = tf.get_variable('b1',   [1, n1])
            w2  = tf.get_variable('w2',   [n1, n2]);  b2 = tf.get_variable('b2', [1, n2])
            w3  = tf.get_variable('w3',   [n2, n3]);  b3 = tf.get_variable('b3', [1, n3])
            net = tf.nn.relu(tf.matmul(s, w1s) + tf.matmul(a, w1a) + b1)
            net = tf.nn.relu(tf.matmul(net, w2) + b2)
            net = tf.nn.relu(tf.matmul(net, w3) + b3)
            return tf.layers.dense(net, 1)

    with tf.variable_scope('Actor'):
        act_eval = _actor(s_ph, 'eval')
        _actor(s__ph, 'target')
    dummy_a = tf.zeros([tf.shape(s_ph)[0], A_DIM])
    with tf.variable_scope('Critic'):
        _critic(s_ph, act_eval, 'eval')
        _critic(s__ph, dummy_a, 'target')

    sess   = tf.Session()
    saver  = tf.train.Saver()
    camry  = Camry_model()

    if checkpoint:
        ckpt_path = os.path.join(args.parent, checkpoint) if not os.path.isabs(checkpoint) else checkpoint
    else:
        folder = os.path.join(args.parent, 'Checkpoints', 'Camry')
        ckpt   = tf.train.latest_checkpoint(folder)
        ckpt_path = ckpt

    if ckpt_path and os.path.exists(ckpt_path + '.index'):
        saver.restore(sess, ckpt_path)
        trained = True
    else:
        sess.run(tf.global_variables_initializer())
        trained = False

    SOC = SOC0 = 0.65
    ep_r = 0.0
    soc_hist, spd_hist, eng_hist, mot_hist, bat_hist = [], [], [], [], []

    spd = spd_arr[:, 0];  acc = accel_arr[:, 0]
    s   = np.array([float(spd)/33.4, (float(acc)+1.5)/3.0, SOC], dtype=np.float32)

    for j in range(spd_arr.shape[1] - 1):
        a_val       = sess.run(act_eval, {s_ph: s[np.newaxis, :]})[0]
        Eng_pwr_opt = float(a_val[0]) * 131000.0

        out, cost, _ = camry.run(spd, acc, Eng_pwr_opt, SOC)
        SOC_new = float(out['SOC'])
        cost    = float(cost)
        ep_r   += cost

        soc_hist.append(SOC_new)
        spd_hist.append(float(spd) * 3.6)           # m/s → km/h
        eng_hist.append(float(out['Eng_pwr']) / 1000)  # W → kW
        mot_hist.append(float(out['Mot_pwr']) / 1000)
        bat_hist.append(float(out['Batt_pwr']) / 1000)

        spd = spd_arr[:, j+1];  acc = accel_arr[:, j+1]
        s   = np.array([float(spd)/33.4, (float(acc)+1.5)/3.0, SOC_new], dtype=np.float32)
        SOC = SOC_new

    cost_eng  = ep_r / 0.72 / 1000.0
    cost_eng += (SOC < SOC0) * (SOC0 - SOC) * (201.6 * 6.5) * 3600 / 42600000 / 0.72
    fuel_100  = cost_eng * (100.0 / total_km)
    violations = sum(1 for v in soc_hist if v < 0.6 or v > 0.85)

    return {
        'algorithm':     'DDPG',
        'trained':       trained,
        'fuel_100km':    round(fuel_100, 4),
        'soc_final':     round(soc_hist[-1], 4),
        'distance_km':   round(total_km, 2),
        'violations':    violations,
        'soc_trajectory': _downsample(soc_hist),
        'speed_profile':  _downsample(spd_hist),
        'eng_power':      _downsample(eng_hist),
        'mot_power':      _downsample(mot_hist),
        'batt_power':     _downsample(bat_hist),
    }


# ─────────────────────────────────────────────────────────────────────────
# Rule-based baseline (thermostat controller)
# ─────────────────────────────────────────────────────────────────────────
def run_rule_based(spd_arr, accel_arr, total_km):
    camry  = Camry_model()
    SOC    = SOC0 = 0.65
    ep_r   = 0.0
    soc_hist, spd_hist, eng_hist, mot_hist, bat_hist = [], [], [], [], []

    for j in range(spd_arr.shape[1] - 1):
        spd = spd_arr[:, j]
        acc = accel_arr[:, j]
        Eng_pwr_opt = 30000.0 if SOC < 0.60 else (0.0 if SOC > 0.80 else 30000.0)

        out, cost, _ = camry.run(spd, acc, Eng_pwr_opt, SOC)
        SOC_new = float(out['SOC'])
        ep_r   += float(cost)

        soc_hist.append(SOC_new)
        spd_hist.append(float(spd) * 3.6)
        eng_hist.append(float(out['Eng_pwr']) / 1000)
        mot_hist.append(float(out['Mot_pwr']) / 1000)
        bat_hist.append(float(out['Batt_pwr']) / 1000)
        SOC = SOC_new

    cost_eng  = ep_r / 0.72 / 1000.0
    cost_eng += (SOC < SOC0) * (SOC0 - SOC) * (201.6 * 6.5) * 3600 / 42600000 / 0.72
    fuel_100  = cost_eng * (100.0 / total_km)
    violations = sum(1 for v in soc_hist if v < 0.6 or v > 0.85)

    return {
        'fuel_100km':    round(fuel_100, 4),
        'soc_final':     round(soc_hist[-1], 4),
        'violations':    violations,
        'soc_trajectory': _downsample(soc_hist),
        'speed_profile':  _downsample(spd_hist),
        'eng_power':      _downsample(eng_hist),
        'mot_power':      _downsample(mot_hist),
        'batt_power':     _downsample(bat_hist),
    }


# ─────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────
_bdc      = np.genfromtxt(args.data, delimiter=',', skip_header=1)
spd_arr   = _bdc[:, 1].reshape(1, -1)
accel_arr = np.zeros_like(spd_arr)
accel_arr[:, 1:] = np.diff(spd_arr, axis=1)
total_km  = float(np.sum(spd_arr)) / 1000.0

if args.algorithm == 'rule_based':
    result = run_rule_based(spd_arr, accel_arr, total_km)
    result['algorithm'] = 'Rule-based'
    result['trained']   = True
    result['distance_km'] = round(total_km, 2)
else:
    result = run_ddpg(spd_arr, accel_arr, total_km, args.checkpoint)

# always include rule-based for comparison
tf.reset_default_graph()
rb = run_rule_based(spd_arr, accel_arr, total_km)
result['rule_based_fuel_100km']    = rb['fuel_100km']
result['rule_based_soc_final']     = rb['soc_final']
result['rule_based_violations']    = rb['violations']
result['rule_based_soc_trajectory'] = rb['soc_trajectory']
result['rule_based_eng_power']     = rb['eng_power']
result['rule_based_mot_power']     = rb['mot_power']
result['rule_based_batt_power']    = rb['batt_power']

print(json.dumps(result), flush=True)
