import random
import time
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
REPO_DIR = MODEL_DIR.parent
sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(MODEL_DIR))

from tqdm import tqdm

from env.JSSP_env import *
from model import SchooLoom
from util.utils import make_fixed_size_instance, PDR, read_instance, read_all_instances
from params import *


def test_brandimarte(model, model_size, parent_path):
    instances = read_all_instances(None, 'brandimarte', classification=False)

    column_names = ['mk{:02d}'.format(i) for i in range(len(instances))]
    column_names.append('Average')

    all_results = {}

    for size in model_size:
        result = []
        model_path = os.path.join(parent_path, size)
        model.load(model_path)

        for i in range(len(instances)):
            env = FJSPEnv([instances[i]])
            obs = env.reset()
            while not env.done.all():
                action = model.predict(obs)
                obs, reward, done = env.step(action)
            result.extend(env.getMakeSpan().tolist())
        print(size, np.mean(result))

        result.append(np.mean(result))

        all_results[size] = result

    df = pd.DataFrame(all_results, index=column_names).T

    save_path = os.path.join('benchmark', 'randimarte_test_results1.xlsx')

    df.to_excel(save_path, index_label='Model_Size')

    return df


def test_Hurink(model, model_size, parent_path):
    i_e = read_all_instances(None, 'hurink_e', classification=True)
    i_r = read_all_instances(None, 'hurink_r', classification=True)
    i_v = read_all_instances(None, 'hurink_v', classification=True)
    dataset_list = {'hurink_e': i_e, 'hurink_r': i_r, 'hurink_v': i_v}
    for key, instance in dataset_list.items():
        print(key)
        for size in model_size:
            result = []
            model_path = os.path.join(parent_path, size)
            model.load(model_path)

            for i in range(len(instance)):
                env = FJSPEnv(instance[i])
                obs = env.reset()
                while not env.done.all():
                    action = model.predict(obs)
                    obs, reward, done = env.step(action)
                result.extend(env.getMakeSpan().tolist())
            print(size, np.mean(result))


def test_dataset_instances(model, name='SD1', folder='1005'):
    valid_instances = read_all_instances(folder, name=name, classification=True)
    makespans = []

    for i in range(len(valid_instances)):
        env = FJSPEnv(valid_instances[i])
        obs = env.reset()
        while not env.done.all():
            action = model.predict(obs)
            obs, reward, done = env.step(action)
        makespans.extend(env.getMakeSpan().tolist())

    print("our model", np.mean(makespans))
    df = pd.DataFrame({'Ours': makespans})
    df.to_csv('makespans_results.csv', index=False)
    print(f"Results saved to makespans_results.csv")


def gantt(model):
    name = ['mk02']
    makespans = []
    instance = read_instance(name[0])
    env = FJSPEnv([instance])
    obs = env.reset()
    while not env.done.all():
        action = model.predict(obs)
        obs, reward, done = env.step(action)
    start_time = env.op_start_time[0].tolist()
    process_time = env.avg_op_proc_time[0].tolist()
    op_arrange = env.op_arrangement[0].tolist()
    op_appertain = env.op_appertain[0].tolist()

    show_gantt(start_time, process_time, op_arrange, op_appertain)
    makespans.extend(env.makeSpan.tolist())


def sample_test(model, folder='1005'):
    sample_times = 100
    instances = read_all_instances(folder, name='test', classification=False)
    maekSpans = []
    with tqdm(total=len(instances), desc="Test Progress", unit="ep", ncols=120, position=0) as progress_bar:
        for instance in instances:
            instance_list = [instance] * sample_times
            env = FJSPEnv(instance_list)
            obs = env.reset()
            while not env.done.all():
                action = model.predict(obs, 'simple')
                obs, reward, done = env.step(action)
            makeSpan = torch.min(env.getMakeSpan()).item()
            maekSpans.append(makeSpan)
            progress_bar.update(1)
            progress_bar.set_postfix({
                'Makespan': makeSpan,
            }, refresh=True)

    print(f'{folder}: {np.mean(maekSpans)}')


if __name__ == '__main__':
    set_seed(41)
    cfg = get_args()
    cfg.device = 'cuda'
    if cfg.device == 'cuda':
        torch.set_default_device('cuda')
    model = SchooLoom(cfg)
    dataset = 'h'

    model_size = ['10_5_n_1']
    parent_path = 'trained_model/test'

    if dataset == 'b':
        test_brandimarte(model, model_size, parent_path)
    elif dataset == 'SD1':
        model.load("trained_model/test/10_5")
        test_dataset_instances(model, 'SD1', '1005')
    elif dataset == 'h':
        test_Hurink(model, model_size, parent_path)
