import configparser


def params_type(x) -> str:
    try:
        int(x)
        return 'int'
    except:
        pass
    try:
        float(x)
        return 'float'
    except:
        pass
    return 'str'


class BertConfig():
    def __init__(self, cfg_file):
        self.bert_config = configparser.ConfigParser()
        self.bert_config.read(cfg_file)
        self._load_cfg()

    def _load_cfg(self):
        for seg in self.bert_config.sections():
            for key, val in self.bert_config[seg].items():
                if params_type(val) == 'int':
                    exec(f"self.{key}=int({val})")
                elif params_type(val) == 'float':
                    exec(f"self.{key}=float({val})")
                elif params_type(val).lower() == 'true':
                    exec(f"self.{key}=True")
                elif params_type(val).lower() == 'false':
                    exec(f"self.{key}=False")
                else:
                    exec(f"self.{key}='{val}'")
