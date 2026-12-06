import numpy as np
import torch


class Machine:
    def __init__(self, index):
        self.id = index
        self.history_op = []
        self.work_time = 0

    def __eq__(self, other):
        return self.id == other.id


class Job:
    def __init__(self, id, process_times, arranges, first_op):
        self.id = id
        self.process_times = process_times
        self.arranges = arranges
        self.first_op = first_op
        self.last_op = first_op + len(self.arranges) - 1
        self.op_num = len(process_times)

    def __eq__(self, other):
        return self.id == other.id
