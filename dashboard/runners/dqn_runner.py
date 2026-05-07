"""
DQN training runner – called as subprocess by the dashboard backend.
Outputs one JSON line per episode to stdout.
Uses CSV driving-cycle data (same format as DDPG runner).
"""
import argparse, json, os, sys

parser = argparse.ArgumentParser()
parser.add_argument('--data',     required=True)
parser.add_argument('--episodes', type=int, default=500)
parser.add_argument('--parent',   required=True)
args = parser.parse_args()

sys.path.insert(0, args.parent)
os.chdir(args.parent)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES']  = '-1'

import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_eager_execution()
tf.logging.set_verbosity(tf.logging.ERROR)

from Camry_model_new import Camry_model
from Priority_Replay import Memory

# ── hyper-params ───────────────────────────────────────────────────────────
MAX_EPISODES         = args.episodes
MEMORY_CAPACITY      = 10000
BATCH_SIZE           = 64
LR                   = 0.001
GAMMA                = 0.9
REPLACE_TARGET_ITER  = 300
EPSILON_INCREMENT    = 0.00001
S_DIM, A_DIM         = 3, 14

np.random.seed(1)
tf.set_random_seed(1)


def _dense(x, units, scope, trainable, c_names, act=tf.nn.relu):
    with tf.variable_scope(scope):
        n_in = x.shape.as_list()[-1]
        w = tf.get_variable('w', [n_in, units],
                            initializer=tf.random_normal_initializer(0, 0.3),
                            collections=c_names, trainable=trainable)
        b = tf.get_variable('b', [1, units],
                            initializer=tf.constant_initializer(0.1),
                            collections=c_names, trainable=trainable)
        return act(tf.matmul(x, w) + b) if act else tf.matmul(x, w) + b


class DQN:
    def __init__(self):
        self.memory          = Memory(capacity=MEMORY_CAPACITY)
        self.learn_step      = 0
        self.epsilon         = 0.0
        self.memory_counter  = 0

        # ── placeholders ──────────────────────────────────────────────────
        self.s       = tf.placeholder(tf.float32, [None, S_DIM], 's')
        self.s_      = tf.placeholder(tf.float32, [None, S_DIM], 's_')
        self.q_tgt   = tf.placeholder(tf.float32, [None, A_DIM], 'q_target')
        self.ISW     = tf.placeholder(tf.float32, [None, 1],     'ISWeights')

        # ── eval network ──────────────────────────────────────────────────
        ec = ['eval_net_params', tf.GraphKeys.GLOBAL_VARIABLES]
        with tf.variable_scope('eval_net'):
            h = _dense(self.s, 200, 'l1', True,  ec)
            h = _dense(h,      100, 'l2', True,  ec)
            h = _dense(h,       50, 'l3', True,  ec)
            self.q_eval = _dense(h, A_DIM, 'out', True, ec, act=None)

        # ── target network ────────────────────────────────────────────────
        tc = ['target_net_params', tf.GraphKeys.GLOBAL_VARIABLES]
        with tf.variable_scope('target_net'):
            h = _dense(self.s_, 200, 'l1', False, tc)
            h = _dense(h,       100, 'l2', False, tc)
            h = _dense(h,        50, 'l3', False, tc)
            self.q_next = _dense(h, A_DIM, 'out', False, tc, act=None)

        t_params = tf.get_collection('target_net_params')
        e_params = tf.get_collection('eval_net_params')
        self.replace_op = [tf.assign(t, e) for t, e in zip(t_params, e_params)]

        # ── loss & train ──────────────────────────────────────────────────
        with tf.variable_scope('loss'):
            self.loss = tf.reduce_mean(
                tf.squared_difference(self.q_tgt, self.q_eval) * self.ISW
            )
        with tf.variable_scope('train_op'):
            self.train_op = tf.train.RMSPropOptimizer(LR).minimize(self.loss)

        self.sess = tf.Session(config=tf.ConfigProto(
            log_device_placement=False, allow_soft_placement=True))
        self.sess.run(tf.global_variables_initializer())
        os.makedirs('Checkpoints/DQN', exist_ok=True)
        self.saver = tf.train.Saver(max_to_keep=MAX_EPISODES)

    def choose_action(self, obs):
        obs = obs[np.newaxis, :]
        if np.random.uniform() < self.epsilon:
            vals = self.sess.run(self.q_eval, {self.s: obs})
            return int(np.argmax(vals))
        return np.random.randint(0, A_DIM)

    def store(self, s, a, r, s_):
        self.memory.store(np.hstack((s, [a], [r], s_)))
        self.memory_counter += 1

    def learn(self):
        if self.learn_step % REPLACE_TARGET_ITER == 0:
            self.sess.run(self.replace_op)

        idx, batch, iw = self.memory.sample(BATCH_SIZE)
        bs, bs_  = batch[:, :S_DIM], batch[:, -S_DIM:]
        ba       = batch[:, S_DIM].astype(int)
        br       = batch[:, S_DIM + 1]

        q_eval, q_next = self.sess.run(
            [self.q_eval, self.q_next], {self.s: bs, self.s_: bs_})
        q_target = q_eval.copy()
        bidx     = np.arange(BATCH_SIZE, dtype=np.int32)
        q_target[bidx, ba] = br + GAMMA * np.max(q_next, axis=1)

        abs_td = np.abs(q_target[bidx, ba] - q_eval[bidx, ba]) * np.array(iw).flatten()
        self.memory.batch_update(idx, abs_td)

        self.sess.run(self.train_op, {
            self.s: bs, self.q_tgt: q_target, self.ISW: iw})

        self.epsilon = min(self.epsilon + EPSILON_INCREMENT, 1.0)
        self.learn_step += 1
        return self.epsilon

    def save(self, step):
        self.saver.save(self.sess, 'Checkpoints/DQN/save_net.ckpt', global_step=step)


# ── load driving cycle ─────────────────────────────────────────────────────
_bdc      = np.genfromtxt(args.data, delimiter=',', skip_header=1)
spd_arr   = _bdc[:, 1].reshape(1, -1)
accel_arr = np.zeros_like(spd_arr)
accel_arr[:, 1:] = np.diff(spd_arr, axis=1)
total_km  = float(np.sum(spd_arr)) / 1000.0

agent     = DQN()
camry     = Camry_model()
total_step = 0
exploration = 0.0

for ep in range(MAX_EPISODES):
    SOC = SOC0 = 0.65
    a_cont = 0.0       # accumulated continuous action
    ep_r = ep_r_all = 0.0
    soc_hist = []

    spd = spd_arr[:, 0];  acc = accel_arr[:, 0]
    s   = np.array([float(spd)/33.4, (float(acc)+1.5)/3.0, SOC], dtype=np.float32)

    for j in range(spd_arr.shape[1] - 1):
        action = agent.choose_action(s)

        deltas = [0, 1/56, -1/56, 2/56, -2/56, 4/56, -4/56,
                  6/56, -6/56, 8/56, -8/56, 10/56, -10/56, 0]
        if action == 13:
            a_cont = 0.0
        else:
            a_cont += deltas[action]
        a_cont = float(np.clip(a_cont, 0, 1))

        Eng_pwr_opt = a_cont * 56000.0
        out, cost, _ = camry.run(spd, acc, Eng_pwr_opt, SOC)
        SOC_new = float(out['SOC'])
        cost    = float(cost)
        r       = -cost
        ep_r   += r
        soc_hist.append(SOC_new)

        if SOC_new < 0.6 or SOC_new > 0.85:
            r = -(350.0 * (0.6 - SOC_new)**2 + cost)

        spd = spd_arr[:, j+1]
        acc = accel_arr[:, j+1]
        s_  = np.array([float(spd)/33.4, (float(acc)+1.5)/3.0, SOC_new], dtype=np.float32)

        agent.store(s, action, r, s_)
        if total_step > MEMORY_CAPACITY and total_step % 5 == 0:
            exploration = agent.learn()

        s = s_;  ep_r_all += r;  total_step += 1;  SOC = SOC_new

    cost_eng  = -ep_r / 0.72 / 1000.0
    cost_eng += (SOC < SOC0) * (SOC0 - SOC) * (201.6 * 6.5) * 3600 / 42600000 / 0.72
    fuel_100  = cost_eng * (100.0 / total_km)
    mean_r    = ep_r_all / spd_arr.shape[1]

    msg = {
        'type':        'episode',
        'episode':     ep,
        'fuel_100km':  round(fuel_100, 4),
        'soc_final':   round(soc_hist[-1] if soc_hist else SOC, 4),
        'mean_reward': round(-mean_r, 5),
        'exploration': round(exploration, 4),
    }
    print(json.dumps(msg), flush=True)

    agent.save(ep + 1)
