from __future__ import annotations

import importlib.util
from numbers import Integral
from typing import TYPE_CHECKING, Any, Dict, NoReturn, Optional, Tuple, Union

from pymarlzooplus.envs import REGISTRY_availability as env_REGISTRY_availability
from pymarlzooplus.utils.environments.task_settings import cooperative_options

if TYPE_CHECKING:
    from pettingzoo import AECEnv, ParallelEnv

    from pymarlzooplus.utils.logger_utils import Logger


def import_error_pt_butterfly() -> NoReturn:
    """Raise an installation error explaining the optional PettingZoo butterfly dependencies.

    Returns:
        NoReturn: This implementation raises; subclasses or callers must provide the
            supported operation.
    """
    raise ImportError(
        "pettingzoo[butterfly] is not installed! "
        "\nInstall it running: \npip install 'pettingzoo[butterfly]'"
    )


def import_error_pt_atari() -> NoReturn:
    """Raise an installation error explaining the optional PettingZoo atari dependencies.

    Returns:
        NoReturn: This implementation raises; subclasses or callers must provide the
            supported operation.
    """
    raise ImportError(
        "pettingzoo[atari] is not installed! "
        "\nInstall it running: \npip install 'pettingzoo[atari]'"
    )


def is_package_installed(package_name: str) -> bool:
    """Return whether Python can locate the requested import package without importing it.

    Args:
        package_name (str): Identifier selecting the environment, algorithm, component, or
            named resource used by this operation.

    Returns:
        bool: whether Python can locate the requested import package without importing it.
    """
    package_spec = importlib.util.find_spec(package_name)
    return package_spec is not None


def atari_rom_error(e: OSError) -> NoReturn:
    """Keep the original game and diagnostic when an Atari factory fails.

    Args:
        e: Backend exception from the selected game's constructor.

    Returns:
        Never returns. The caller cannot initialize a wrapper without a backend.

    Raises:
        OSError: A missing ROM error with setup guidance and the original cause,
            or the unchanged backend exception for other I/O failures.
    """
    if "Please install roms using AutoROM tool" not in str(e):
        raise e
    setup = "" if is_package_installed("AutoROM") else "Run 'pip install autorom' first. "
    raise OSError(f"{e}\n{setup}Run AutoROM to review the license and install the ROMs.") from e


def import_error_pt_classic() -> NoReturn:
    """Raise an installation error explaining the optional PettingZoo classic dependencies.

    Returns:
        NoReturn: This implementation raises; subclasses or callers must provide the
            supported operation.
    """
    raise ImportError(
        "pettingzoo[classic] is not installed! "
        "\nInstall it running: \npip install 'pettingzoo[classic]'"
    )


def import_error_pt_mpe() -> NoReturn:
    """Raise an installation error explaining the optional PettingZoo mpe dependencies.

    Returns:
        NoReturn: This implementation raises; subclasses or callers must provide the
            supported operation.
    """
    raise ImportError(
        "pettingzoo[mpe] is not installed! \nInstall it running: \npip install 'pettingzoo[mpe]'"
    )


def import_error_pt_sisl() -> NoReturn:
    """Raise an installation error explaining the optional PettingZoo sisl dependencies.

    Returns:
        NoReturn: This implementation raises; subclasses or callers must provide the
            supported operation.
    """
    raise ImportError(
        "pettingzoo[sisl] is not installed! \nInstall it running: \npip install 'pettingzoo[sisl]'"
    )


def _validate_particle_counts(env_name: str, options: Dict[str, Any]) -> None:
    """Validate explicit MPE populations while retaining simulator defaults.

    Args:
        env_name: PettingZoo versioned scenario name.
        options: Requested scenario settings including any population overrides.

    Returns:
        None. Leaves omitted counts to the pinned backend. In particular,
        World Comm supplies two food locations and two forests. Each missing
        location changes the native observation and may also change rewards.

    Raises:
        ValueError: A supplied count is invalid or an empty population would
            leave no acting agent or an undefined nearest-target reward.
    """
    if env_name in ("simple_adversary_v3", "simple_spread_v3"):
        minima = {"N": 2}
    elif env_name == "simple_tag_v3":
        minima = {"num_good": 0, "num_adversaries": 0, "num_obstacles": 0}
    elif env_name == "simple_world_comm_v3":
        # Adversaries minimize distance to good agents and good agents to food.
        # Empty sets would first fail in the backend's reward calculation.
        minima = {
            "num_good": 1,
            "num_adversaries": 0,
            "num_obstacles": 0,
            "num_food": 1,
            "num_forests": 0,
        }
    else:
        return

    for field, minimum in minima.items():
        if field in options:
            count = options[field]
            if isinstance(count, bool) or not isinstance(count, Integral) or count < minimum:
                raise ValueError(f"{env_name} requires integer {field} >= {minimum}")
    if env_name == "simple_tag_v3":
        if options.get("num_good") == 0 and options.get("num_adversaries") == 0:
            raise ValueError("simple_tag_v3 requires num_good or num_adversaries to be positive")


def _integer_option(
    options: Dict[str, Any],
    field: str,
    default: Optional[int] = None,
    minimum: int = 1,
    choices: Tuple[int, ...] = (),
) -> None:
    """Resolve one integer simulator option before importing its backend.

    Args:
        options: Private copy of the arguments sent to the environment.
        field: Backend keyword to validate.
        default: Wrapper default when the caller omitted the option. None leaves
            the keyword absent so the installed simulator chooses its own default.
        minimum: Inclusive lower bound.
        choices: Allowed values when the backend supports a fixed set.

    Returns:
        None. Normalizes supplied integers in the private simulator arguments.

    Raises:
        ValueError: The supplied value is a boolean, a noninteger or outside
            the supported range. These checks also apply under Python -O.
    """
    if field not in options and default is None:
        return
    value = options.get(field, default)
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}, received {value!r}")
    if choices and value not in choices:
        raise ValueError(f"{field} must be one of {choices}, received {value!r}")
    options[field] = int(value)


def pettingzoo_make(env_name: str, kwargs: Dict[str, Any]) -> Union[AECEnv, ParallelEnv]:
    """Import and construct the selected supported PettingZoo environment.

    Use the parallel API for simultaneous-action tasks and the environment API for classic
    turn-based games. Missing optional dependencies produce family-specific installation
    guidance.

    Args:
        env_name (str): Identifier selecting the environment, algorithm, component, or named
            resource used by this operation.
        kwargs (Dict[str, Any]): Named configuration values passed to the selected
            component; supported keys depend on that component.

    Returns:
        Constructed simultaneous-action or classic turn-based environment.

    Raises:
        ValueError: Invalid scenario, action settings, observation mode or particle counts.
        ImportError: The simulator's optional dependencies are unavailable.
        OSError: Atari could not load a ROM or another required resource.
    """

    _validate_particle_counts(env_name, kwargs)
    kwargs = cooperative_options(env_name, kwargs)

    #### Butterfly environments ####

    if env_name == "pistonball_v6":
        try:
            from pettingzoo.butterfly import pistonball_v6

            return pistonball_v6.parallel_env(**kwargs)  # Parallel mode

        except ImportError:
            import_error_pt_butterfly()

    elif env_name == "cooperative_pong_v5":
        try:
            from pettingzoo.butterfly import cooperative_pong_v5

            return cooperative_pong_v5.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_butterfly()

    elif env_name == "knights_archers_zombies_v10":
        for field in ("vector_state", "use_typemasks", "sequence_space"):
            if kwargs.setdefault(field, False) is not False:
                raise ValueError(f"{env_name} requires {field}=False for RGB observations")

        try:
            from pettingzoo.butterfly import knights_archers_zombies_v10

            return knights_archers_zombies_v10.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_butterfly()

    #### Atari environments ####

    elif env_name == "entombed_cooperative_v3":
        try:
            from pettingzoo.atari import entombed_cooperative_v3

            return entombed_cooperative_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "space_invaders_v2":
        try:
            from pettingzoo.atari import space_invaders_v2

            return space_invaders_v2.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "basketball_pong_v3":
        _integer_option(kwargs, "num_players", 2, choices=(2, 4))

        try:
            from pettingzoo.atari import basketball_pong_v3

            return basketball_pong_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "boxing_v2":
        try:
            from pettingzoo.atari import boxing_v2

            return boxing_v2.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "combat_plane_v2":
        if kwargs.get("game_version", "bi-plane") not in ("jet", "bi-plane"):
            raise ValueError("combat_plane_v2 game_version must be 'jet' or 'bi-plane'")

        try:
            # There is an inconsistency in PettingZoo Documentation,
            # they say to import like this
            # (top of the page: https://pettingzoo.farama.org/environments/atari/combat_plane/):
            # from pettingzoo.atari import combat_jet_v1
            # then, they use (https://pettingzoo.farama.org/environments/atari/combat_plane/#environment-parameters):
            # combat_plane_v2.env(game_version="jet", guided_missile=True)
            from pettingzoo.atari import combat_plane_v2

            return combat_plane_v2.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "combat_tank_v2":
        try:
            # There is an inconsistency in PettingZoo Documentation,
            # they say to import like this
            # (top of the page: https://pettingzoo.farama.org/environments/atari/combat_tank/):
            # from pettingzoo.atari import combat_tank_v3
            # then, they use (https://pettingzoo.farama.org/environments/atari/combat_tank/#environment-parameters):
            # combat_tank_v2.env(has_maze=True, is_invisible=False, billiard_hit=True)
            from pettingzoo.atari import combat_tank_v2

            return combat_tank_v2.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "double_dunk_v3":
        try:
            from pettingzoo.atari import double_dunk_v3

            return double_dunk_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "entombed_competitive_v3":
        try:
            from pettingzoo.atari import entombed_competitive_v3

            return entombed_competitive_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "flag_capture_v2":
        try:
            from pettingzoo.atari import flag_capture_v2

            return flag_capture_v2.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "foozpong_v3":
        # PettingZoo selects the four-player team game (ROM mode 21) by
        # default. Mode 19 is the explicit two-player variant. Do not copy
        # the two-player default from the other Pong environments here.
        _integer_option(kwargs, "num_players", choices=(2, 4))

        try:
            from pettingzoo.atari import foozpong_v3

            return foozpong_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "ice_hockey_v2":
        try:
            from pettingzoo.atari import ice_hockey_v2

            return ice_hockey_v2.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "joust_v3":
        try:
            from pettingzoo.atari import joust_v3

            return joust_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "mario_bros_v3":
        try:
            from pettingzoo.atari import mario_bros_v3

            return mario_bros_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "maze_craze_v3":
        if kwargs.get("game_version", "robbers") not in ("robbers", "race", "capture"):
            raise ValueError("maze_craze_v3 game_version must be 'robbers', 'race' or 'capture'")
        # PettingZoo 1.24.3 spells its public keyword "visibilty_level".
        if "visibilty_level" in kwargs:
            _integer_option(kwargs, "visibilty_level", 0, minimum=0, choices=(0, 1, 2, 3))

        try:
            from pettingzoo.atari import maze_craze_v3

            return maze_craze_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "othello_v3":
        try:
            from pettingzoo.atari import othello_v3

            return othello_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "pong_v3":
        _integer_option(kwargs, "num_players", 2, choices=(2, 4))

        try:
            from pettingzoo.atari import pong_v3

            return pong_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "quadrapong_v4":
        try:
            from pettingzoo.atari import quadrapong_v4

            return quadrapong_v4.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "space_war_v2":
        try:
            from pettingzoo.atari import space_war_v2

            return space_war_v2.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "surround_v2":
        try:
            from pettingzoo.atari import surround_v2

            return surround_v2.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "tennis_v3":
        try:
            from pettingzoo.atari import tennis_v3

            return tennis_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "video_checkers_v4":
        try:
            from pettingzoo.atari import video_checkers_v4

            return video_checkers_v4.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "volleyball_pong_v3":
        _integer_option(kwargs, "num_players", 4, choices=(2, 4))

        try:
            # There is an inconsistency in PettingZoo Documentation,
            # they say to import like this
            # (top of the page: https://pettingzoo.farama.org/environments/atari/volleyball_pong/):
            # from pettingzoo.atari import volleyball_pong_v2
            # then, they use (https://pettingzoo.farama.org/environments/atari/volleyball_pong/#environment-parameters):
            # volleyball_pong_v3.env(num_players=4)
            from pettingzoo.atari import volleyball_pong_v3

            return volleyball_pong_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "warlords_v3":
        try:
            from pettingzoo.atari import warlords_v3

            return warlords_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    elif env_name == "wizard_of_wor_v3":
        try:
            from pettingzoo.atari import wizard_of_wor_v3

            return wizard_of_wor_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_atari()

        except OSError as e:
            atari_rom_error(e)

    #### Classic environments ####

    elif env_name == "chess_v6":
        if "max_cycles" in kwargs.keys():
            del kwargs["max_cycles"]

        try:
            from pettingzoo.classic import chess_v6

            return chess_v6.env(**kwargs)

        except ImportError:
            import_error_pt_classic()

    elif env_name == "connect_four_v3":
        if "max_cycles" in kwargs.keys():
            del kwargs["max_cycles"]

        try:
            from pettingzoo.classic import connect_four_v3

            return connect_four_v3.env(**kwargs)

        except ImportError:
            import_error_pt_classic()

    elif env_name == "gin_rummy_v4":
        if "max_cycles" in kwargs.keys():
            del kwargs["max_cycles"]

        try:
            from pettingzoo.classic import gin_rummy_v4

            return gin_rummy_v4.env(**kwargs)

        except ImportError:
            import_error_pt_classic()

    elif env_name == "go_v5":
        if "max_cycles" in kwargs.keys():
            del kwargs["max_cycles"]

        try:
            from pettingzoo.classic import go_v5

            return go_v5.env(**kwargs)

        except ImportError:
            import_error_pt_classic()

    elif env_name == "hanabi_v5":
        kwargs.pop("max_cycles", None)
        _integer_option(kwargs, "players", 2, choices=(2, 3, 4, 5))
        hand_size = 4 if kwargs["players"] >= 4 else 5
        _integer_option(kwargs, "hand_size", hand_size, choices=(hand_size,))

        try:
            from pettingzoo.classic import hanabi_v5

            return hanabi_v5.env(**kwargs)

        except ImportError:
            import_error_pt_classic()

    elif env_name == "leduc_holdem_v4":
        if "max_cycles" in kwargs.keys():
            del kwargs["max_cycles"]

        try:
            from pettingzoo.classic import leduc_holdem_v4

            return leduc_holdem_v4.env(**kwargs)

        except ImportError:
            import_error_pt_classic()

    elif env_name == "rps_v2":
        _integer_option(kwargs, "num_actions", 3, choices=(3, 5))

        try:
            from pettingzoo.classic import rps_v2

            return rps_v2.env(**kwargs)

        except ImportError:
            import_error_pt_classic()

    elif env_name == "texas_holdem_no_limit_v6":
        kwargs.pop("max_cycles", None)
        _integer_option(kwargs, "num_players", 2, minimum=2)

        try:
            from pettingzoo.classic import texas_holdem_no_limit_v6

            return texas_holdem_no_limit_v6.env(**kwargs)

        except ImportError:
            import_error_pt_classic()

    elif env_name == "texas_holdem_v4":
        kwargs.pop("max_cycles", None)
        _integer_option(kwargs, "num_players", 2, minimum=2)

        try:
            from pettingzoo.classic import texas_holdem_v4

            return texas_holdem_v4.env(**kwargs)

        except ImportError:
            import_error_pt_classic()

    elif env_name == "tictactoe_v3":
        if "max_cycles" in kwargs.keys():
            del kwargs["max_cycles"]

        try:
            from pettingzoo.classic import tictactoe_v3

            return tictactoe_v3.env(**kwargs)

        except ImportError:
            import_error_pt_classic()

    #### MPE environments ####

    elif env_name == "simple_v3":
        try:
            from pettingzoo.mpe import simple_v3

            return simple_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_mpe()

    elif env_name == "simple_adversary_v3":
        try:
            from pettingzoo.mpe import simple_adversary_v3

            return simple_adversary_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_mpe()

    elif env_name == "simple_crypto_v3":
        try:
            from pettingzoo.mpe import simple_crypto_v3

            return simple_crypto_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_mpe()

    elif env_name == "simple_push_v3":
        try:
            from pettingzoo.mpe import simple_push_v3

            return simple_push_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_mpe()

    elif env_name == "simple_reference_v3":
        try:
            from pettingzoo.mpe import simple_reference_v3

            return simple_reference_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_mpe()

    elif env_name == "simple_speaker_listener_v4":
        try:
            from pettingzoo.mpe import simple_speaker_listener_v4

            return simple_speaker_listener_v4.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_mpe()

    elif env_name == "simple_spread_v3":
        try:
            from pettingzoo.mpe import simple_spread_v3

            return simple_spread_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_mpe()

    elif env_name == "simple_tag_v3":
        try:
            from pettingzoo.mpe import simple_tag_v3

            return simple_tag_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_mpe()

    elif env_name == "simple_world_comm_v3":
        try:
            from pettingzoo.mpe import simple_world_comm_v3

            return simple_world_comm_v3.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_mpe()

    #### SISL environments ####

    elif env_name == "multiwalker_v9":
        _integer_option(kwargs, "n_walkers", 3, minimum=2)
        _integer_option(kwargs, "terrain_length", 200, minimum=50)

        try:
            from pettingzoo.sisl import multiwalker_v9

            return multiwalker_v9.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_sisl()

    elif env_name == "pursuit_v4":
        _integer_option(kwargs, "x_size", 16, minimum=2)
        _integer_option(kwargs, "y_size", 16, minimum=2)
        _integer_option(kwargs, "n_evaders", 30)
        _integer_option(kwargs, "n_pursuers", 8)
        _integer_option(kwargs, "obs_range", 7)
        _integer_option(kwargs, "n_catch", 2)

        try:
            from pettingzoo.sisl import pursuit_v4

            return pursuit_v4.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_sisl()

    elif env_name == "waterworld_v4":
        # PettingZoo 1.24.3 forwards omitted settings to WaterworldBase. Its
        # constructor uses 2 pursuers, a capture threshold of 1 and 30 sensors.
        # The example in the upstream module uses 5, 2 and 20, which changes
        # team size, capture rewards and the observation width (242 to 162).
        # Even a partial override must leave every other choice to the backend.
        _integer_option(kwargs, "n_pursuers")
        # WaterworldBase.get_sensor_readings concatenates one array per
        # object in each of these groups, even on reset. An empty group
        # fails inside NumPy before PettingZoo can return an observation.
        _integer_option(kwargs, "n_evaders")
        _integer_option(kwargs, "n_poisons")
        _integer_option(kwargs, "n_obstacles")
        _integer_option(kwargs, "n_coop", minimum=0)
        _integer_option(kwargs, "n_sensors")
        # Leave obstacle_coord untouched. PettingZoo distinguishes the default
        # central obstacle, explicit coordinates and random placement (None).
        # The simulator checks the coordinate count against n_obstacles.

        try:
            from pettingzoo.sisl import waterworld_v4

            return waterworld_v4.parallel_env(**kwargs)

        except ImportError:
            import_error_pt_sisl()

    else:
        raise ValueError(f"Environment '{env_name}' is not supported.")


def check_env_installation(env_name: str, env_registry: Dict[str, str], logger: Logger) -> None:
    """Check whether the requested environment is registered and report missing optional packages
    through the logger.

    Args:
        env_name (str): Identifier selecting the environment, algorithm, component, or named
            resource used by this operation.
        env_registry (Dict[str, str]): Environment availability messages indexed by registry
            name; an empty message indicates successful import.
        logger (Logger): Experiment logger receiving scalar training statistics and console
            messages.

    Returns:
        None: No value is returned.

    Raises:
        ValueError: The requested backend is unknown or its dependencies are unavailable.
    """

    if env_name not in list(env_registry.keys()):
        if env_name in env_REGISTRY_availability:
            logger.console_logger.error(
                "\n###########################################"
                f"\nThe requirements for the selected type of environment '{env_name}' have not been installed! "
                "\nPlease follow the installation instruction in the README files."
                "\n###########################################"
            )
        else:
            logger.console_logger.error(
                "\n###########################################"
                f"\nThe selected type of environment '{env_name}' is not supported!"
                f"\nPlease choose one of the following: \n{env_REGISTRY_availability}"
                "\n###########################################"
            )
        raise ValueError(f"Unknown or unavailable environment: {env_name}")
