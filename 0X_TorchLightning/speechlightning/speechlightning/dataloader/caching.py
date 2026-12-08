import hashlib
import importlib.metadata
import math
import pickle
import subprocess
import sys
import warnings
from functools import lru_cache
from pathlib import Path
from random import randint

import omegaconf
from numpy.random import Generator
from pytorch_lightning.callbacks import Callback
from torch.utils.data import Dataset

from speechlightning.utils.path_utils import get_default_cache_dir


class ChangeCacheDirectory(Callback):
    """A Callback for changing the cache directory.

    It changes the cache_parent_directory for all objects that have this attribute.
    The attribute is searched for recursively in the pytorch datamodule.

    Attributes:
        new_directory_path: A string containing the new directory path
    """

    def __init__(self, directory_path):
        super().__init__()
        self.new_directory_path = directory_path

    def setup(self, trainer, pl_module, stage):
        """Function starts the search process for fitting attributes.

        Is called by pytorchlightning before traing, test, prediction,..
        """
        self._crawler(trainer.datamodule)

    def _crawler(self, obj):
        """Examines an object recursively in search for "cache_parent_directory" and overwrite this property

        The object is examined for objects that have the attribute "cache_parent_directory"
        This normally this applies to datasets.
        If a fitting attribute is found, it will be overwritten with the new value.
        CAUTION: Search stops if object has not the attribute "cache_parent_directory" or the elements in dict and list do not have this attribute.

        Args:
            obj : The object that is examined
        """
        if hasattr(obj, "cache_parent_directory"):
            self._change_dir(obj)
        # iterates through all attributes of the object
        for attr in dir(obj):
            attr_value = getattr(obj, attr)
            if hasattr(attr_value, "cache_parent_directory"):
                self._change_dir(attr_value)
                self._crawler(attr_value)

            # search also in the elements of dict, list, tuple, set
            elif isinstance(attr_value, (dict, omegaconf.dictconfig.DictConfig)):
                for i, k in attr_value.items():
                    if hasattr(k, "cache_parent_directory"):
                        self._change_dir(k)
                        self._crawler(k)
            elif isinstance(attr_value, (list, tuple, omegaconf.listconfig.ListConfig)):
                for k in attr_value:
                    if hasattr(k, "cache_parent_directory"):
                        self._change_dir(k)
                        self._crawler(k)

    def _change_dir(self, obj):
        """Overwrite the old path with the new one.

        Args:
            obj : CacheableDataset or other object with the attribute "cache_parent_directory"
        """
        obj.cache_parent_directory = self.new_directory_path
        obj.cache_directory = Path(obj.cache_parent_directory, str(obj.cache_id))
        if obj.cache_active:
            obj.cache_directory.mkdir(parents=True, exist_ok=True)
            # write human-readable cache information
            obj.write_cache_information()

            # initalize lru_cache
            obj._initialize_lru_cache()

            # reset error
            obj.cache_error = False


class CacheableDataset(Dataset):
    """A class that addds the feature caching to the torch.utils.data.Dataset

    How to change a Dataset to a CacheableDataset?
    1. Change Parent class from Dataset to CacheableDataset.
    2. Add the following arguments to the __init__(): cache_active = False, max_cache_space = 10*10**9, n_samples_item_size=100.
    3. Add "self._initialize_cache_parameter(cache_active, max_cache_space, n_samples_item_size)" at the end(!) of the __init__() function
    4. Put the @cache decorator around the __getitem__()

    Attributes:
        cache_active: A boolean that activates the caching.
        cache_id: A unique id for the dataset and its attributes. The same id means the same data.
        cache_parent_directory: Directory path for the different datasets
        cache_directory: Directory path for this dataset
        cache_information: human-readable information about the cache
        max_cache_space: The maximal avaiable space in the lru_cache
        n_samples_item_size: The sample size used for calculating the size of the items.

    """

    def __init__(self, *args, cache_parent_directory=None, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.cache_parent_directory = Path(cache_parent_directory or get_default_cache_dir())

    def __len__():
        """Length of the dataset.

        Necessary for the caching.

        Raises:
            NotImplementedError: If not implemented by Child Class.
        """
        raise NotImplementedError("Subclasses should implement this method")

    def _initialize_cache_parameter(
        self, cache_active, max_cache_space, n_samples_item_size
    ) -> None:
        """Initialize everything needed for caching

        IMPORTANT: This function needes to be called at the end of the __init__ method of the child class!

        It also starts the generation of the cache_id. Everything that is done after the call, is not included in the cache_id.
        This method handles the cache directory, the cache information and the maxsize of the lru_cache(short-term cache)


        Args:
            cache_active: A boolean that activates the cache
            max_cache_space: An integer for the maximum size of the cache.
            n_samples_item_size: Sample size for measuring the mean size of a dataset item
            cache_error: A boolean errorstate if caching is not available e.g. missing directory
        """
        self.cache_active = cache_active
        self.max_cache_space = max_cache_space
        self.n_samples_item_size = n_samples_item_size
        self.cache_error = False

        if self.cache_active:
            # create unique cache_id
            self.cache_id = self.get_cache_id()

            if self.cache_parent_directory.exists():
                self.cache_directory = Path(
                    self.cache_parent_directory, str(self.cache_id)
                )
                self.cache_directory.mkdir(parents=False, exist_ok=True)

                # write human-readable cache information
                self.write_cache_information()

                # initalize lru_cache

                self._initialize_lru_cache()
            else:
                warnings.warn(f"Cache directory {self.cache_parent_directory} does not exist, caching of "
                              f"{self.__class__.__name__} is disabled. Create it or set paths.cache_dir / SL_CACHE_DIR.")
                self.cache_error = True

    def get_cache_id(self):
        """Creates the cache_id.

        CAUTION: If the original data changes, but the file list does not also change as a result of these changes,
        the id will remain the same.

        Returns:
            str: unique id for this dataset
        """
        # Id contais part for the code version and for the dataset instance
        id = self.get_id(self.get_git_hash() + self.get_id(self))[0:20]

        return id

    def get_git_hash(self):
        """Get the hash for the current commit.

        It is needed to verify that the code is the same.
        CAUTION: Execution of the commited version and the same version but with additional uncommited changes lead to the same id.
        It is adviced to cache only with a commited version without uncommited changes.

        Without a git checkout (e.g. a downloaded archive) or without git installed, the installed package
        version is used instead. Code changes then only invalidate the cache if the version is bumped.

        Returns:
            str: hash of the commit, or 'v<package version>' as fallback
        """
        current_directory = Path(__file__).parent.resolve()
        try:
            git_hash = (
                subprocess.check_output(
                    ["git", "-C", current_directory, "rev-parse", "--short", "HEAD"],
                    stderr=subprocess.DEVNULL,
                )
                .decode("ascii")
                .strip()
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            try:
                git_hash = "v" + importlib.metadata.version("speechlightning")
            except importlib.metadata.PackageNotFoundError:
                git_hash = "unknown"
        return git_hash

    def get_id(self, object):
        """Get a unique id for the object.

        The method is calling itself recursively.
        It cast every object to a string so that a hash can be generated.


        Args:
            object: The object for which the id is created.

        Returns:
            str: The unique id.
        """
        if isinstance(object, str):
            id = hashlib.sha256(object.encode()).hexdigest()
            return id

        elif isinstance(object, (dict, omegaconf.dictconfig.DictConfig)):
            # iterate through dict object
            dict_id = ""
            for k, v in object.items():
                if k != "_handle":  # ignore _handle attribute of omegaconf objects
                    dict_id += self.get_id(v)
            return self.get_id(dict_id)

        elif isinstance(object, (list, tuple, omegaconf.listconfig.ListConfig)):
            # iterate through list,tuple
            list_id = ""
            for v in object:
                list_id += self.get_id(v)
            return self.get_id(list_id)

        elif isinstance(object, Generator):
            # Generator is used for the random number generator. The state is changed by the seed.
            return self.get_id(object.bit_generator.state)

        elif callable(object):
            # The callable object itself can't be used for the id because it includes a random memory adress.
            name = str(object.__name__)
            module = str(object.__module__)
            doc = str(object.__doc__)
            return self.get_id(name + module + doc)

        elif hasattr(object, "__dict__"):
            # CacheableDataset and Transform have this attribute, among others
            return self.get_id(vars(object))

        else:
            return self.get_id(str(object))

    def write_cache_information(self):
        """Write human-readable file of all attributes and all sub(-sub...)-attributes to the cache_directory."""
        file_path = Path(self.cache_directory, "_information.txt")

        cache_information = (
            "Git commit: "
            + self.get_git_hash()
            + "\n"
            + self.get_cache_information(self)
        )

        if not file_path.exists():
            with open(file_path, "a+") as information_file:
                print(cache_information, file=information_file)

    def get_cache_information(self, object, n_indent=0):
        """Get all attributes and sub(-sub...)-attributes recursively for the cache information.

        It works in a similar way to self.get_id().


        Args:
            object: The object for which the information is created.
            n_indent: It indicates how many indentations are placed before the information. Defaults to 0.

        Returns:
            str: The information string.
        """
        indent = "  "
        if isinstance(object, str):
            return n_indent * indent + str(object) + n_indent * indent + "\n"
        elif isinstance(object, (dict, omegaconf.dictconfig.DictConfig)):
            dict_string = n_indent * indent + "{\n"
            for k, v in object.items():
                dict_string += (
                    (n_indent + 1) * indent
                    + k
                    + ":\n"
                    + self.get_cache_information(v, n_indent=n_indent + 2)
                )
            dict_string += n_indent * indent + "}\n"
            return dict_string
        elif isinstance(object, (list, tuple, omegaconf.listconfig.ListConfig)):
            list_string = n_indent * indent + "[\n"
            for v in object:
                list_string += self.get_cache_information(v, n_indent=n_indent + 1)
            list_string += n_indent * indent + "]\n"
            return list_string
        elif isinstance(object, Generator):
            return n_indent * indent + str(object.bit_generator.state) + "\n"
        elif callable(object):
            name = n_indent * indent + "function name: " + str(object.__name__) + ":\n"
            module = n_indent * indent + "module: " + str(object.__module__) + ":\n"
            doc = n_indent * indent + "doc: " + str(object.__doc__) + "\n"
            return name + module + doc
        elif hasattr(object, "__dict__"):
            object_string = n_indent * indent + str(object) + ": \n"

            return object_string + self.get_cache_information(
                vars(object), n_indent=n_indent + 1
            )

        else:
            return n_indent * indent + str(object) + "\n"

    def calculate_item_size(self, n_samples_item_size):
        """Calculate the mean size of the items in the dataset

        Args:
            n_samples_item_size: The sample size used for calculating the size of the items.

        Returns:
            float: The mean size of the items in the dataset
        """
        mean_size = 0
        n = 1
        for i in range(n_samples_item_size):
            # samples random items of the dataset
            index = randint(0, (self.__len__() - 1))
            item = self.__getitem__(index)
            size_of_item = sys.getsizeof(item)

            # update mean size
            mean_size = mean_size + (size_of_item - mean_size) / n
            n = n + 1

        return mean_size

    def _initialize_lru_cache(self):
        """Initalizes the lru_cache

        Calculates the max number of calls that are saved in the lru_cache and applies the decorator.

        """
        item_size = self.calculate_item_size(
            n_samples_item_size=self.n_samples_item_size
        )
        cache_size = (
            self.max_cache_space - (200 * 10**6)
        ) / item_size  # with 200 MB buffer
        cache_size = max(0, cache_size)
        cache_size = math.floor(cache_size)
        self.load_longterm_cache = lru_cache(maxsize=cache_size)(
            self.load_longterm_cache
        )  # Decorate load_longterm_cache with lru_cache

    def cache_exist(self, index):
        """Checks if the item with the index is already in the cache_directory.

        It is called by the cache wrapper.

        Args:
            index (int): Index for the item in the dataset.

        Returns:
            bool: Returns if item is already in the cache_directory.
        """
        if Path(self.cache_directory, str(index)).with_suffix(".pkl").is_file():
            return True
        else:
            return False

    def load_longterm_cache(self, index):
        """Load the dataset item from cache.

        It is called by the cache wrapper.

        Args:
            index (int): Index of the dataset item.

        Returns:
            type is dataset dependent: The dataset item.
        """
        # print("load_longterm_cache")
        cache_path = Path(self.cache_directory, str(index)).with_suffix(".pkl")
        with open(cache_path, "rb") as cache:
            item = pickle.load(file=cache)

        return item

    def fill_longterm_cache(self, index, item):
        """Fill the cache_directory with items of the dataset

        Args:
            index (inte): Index of the item.
            item: Item which is added to the cache.
        """
        # print("fill_longterm_cache")
        cache_path = Path(self.cache_directory, str(index)).with_suffix(".pkl")
        with open(cache_path, "wb") as cache:
            pickle.dump(obj=item, file=cache)


def cache(getitem):
    """Decorator fot __getitem__ method in dataset.

    It is defined outside the CacheableDataset class due to restrictions imposedy by python iteself.

    Args:
        getitem (function): The __getitem__ method that should be cached.
    """

    def wrapper(dataset, index, *args, **kwargs):
        if not dataset.cache_active or dataset.cache_error:
            return getitem(dataset, index, *args, **kwargs)
        else:
            cache_exist = dataset.cache_exist(index)
            if cache_exist:
                return dataset.load_longterm_cache(index, *args, **kwargs)
            else:
                item = getitem(dataset, index, *args, **kwargs)
                dataset.fill_longterm_cache(index, item)
                return item

    wrapper.is_wrapped = (
        True  # property for verifying implementation of decorator. Used in unittest.
    )
    return wrapper
