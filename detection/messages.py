from datetime import datetime
from math import floor

from clustering.dbscan import DBSCANClusterer
from clustering.service import MessageClusterer
from .spam import SpamMessageClassifier


class TelegramAttackDetector:
    def __init__(self, language, participants_count):
        self.__participants = participants_count
        self.normal_frequency = floor(self.__participants ** 0.8 / 2 + 5)
        self.__spam_classifier = SpamMessageClassifier(language)
        self.__topic_clusterer = MessageClusterer(DBSCANClusterer())

        self.__participants_flag = False
        self.__frequency_flag = False

    def analyze_messages(self, current_participants, message_list):
        res_str = ''
        self.__check_participants(current_participants)
        self.__check_frequency(len(message_list))
        filtered_messages, contains_spam = (
            self.__spam_classifier.filter_messages(message_list)
        )

        if contains_spam:
            self.__check_frequency(len(filtered_messages))

        if self.__frequency_flag:
            cluster = self.__check_topic(filtered_messages)
            if len(filtered_messages) - len(cluster) <= self.normal_frequency:
                res_str = 'Information attack detected.\n'
            else:
                res_str = 'Suspicious activity detected.\n'
        else:
            if contains_spam:
                res_str = 'Spam attack detected.\n'

        if self.__participants_flag:
            res_str += 'Suspicious number of users joined chat.'

        if res_str:
            res_str = '[' + datetime.now().strftime("%H:%M") + '] ' + res_str
            print(res_str)
        else:
            print('[' + datetime.now().strftime("%H:%M") + '] ' + 'No information attack')

        return res_str

    def __check_participants(self, current_participants):
        if self.__participants < 30:
            if current_participants - self.__participants >= 3:
                self.__participants_flag = True
        elif self.__participants / current_participants >= 0.1:
            self.__participants_flag = True
        else:
            self.__participants_flag = False
        self.__participants = current_participants

    def __check_frequency(self, msg_length):
        self.normal_frequency = floor(self.__participants ** 0.8 / 2 + 5)
        if msg_length > self.normal_frequency:
            self.__frequency_flag = True
        else:
            self.__frequency_flag = False

    def __check_topic(self, messages):
        return self.__topic_clusterer.largest_cluster(messages)
